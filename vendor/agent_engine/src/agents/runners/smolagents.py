"""
Runner for smolagents framework.
"""

import logging
import re
import sys
import importlib.util
from typing import Any, Dict, Optional
from pathlib import Path

from core.runtime.settings import step_limits

from ..spec import AgentSpec, AgentResult
from .base import BaseAgentRunner

logger = logging.getLogger(__name__)

try:
    from smolagents import CodeAgent
    SMOLAGENTS_AVAILABLE = True
except ImportError:
    logger.warning("smolagents not available")
    SMOLAGENTS_AVAILABLE = False
    CodeAgent = None


def reached_step_limit(agent, budget, error=None):
    if error is not None:
        # The SDK can raise while generating its fallback answer, before it writes the limit event.
        if type(error).__name__ == "AgentMaxStepsError" or getattr(agent, "step_number", 0) > budget:
            return True
    memory = getattr(agent, "memory", None)
    return any(
        type(getattr(step, "error", None)).__name__ == "AgentMaxStepsError"
        for step in getattr(memory, "steps", ())
    )


class SmolagentsRunner(BaseAgentRunner):
    """Runner for smolagents framework (CodeAgent, ToolCallingAgent)."""

    def __init__(self, output_dir, task_root, task, terminal):
        """Initialize smolagents runner."""
        self.output_dir = output_dir
        self.task_root = task_root
        self.task = task
        self.terminal = terminal
        if not SMOLAGENTS_AVAILABLE:
            logger.warning("smolagents not available, runner will fail")

    def run(self, spec: AgentSpec, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResult:
        """Run a smolagents agent.

        Args:
            spec: Agent specification
            task: Task/query for the agent
            context: Optional context from other agents

        Returns:
            AgentResult with execution outcome
        """
        if not SMOLAGENTS_AVAILABLE:
            raise ImportError("smolagents is not available")
        model = None
        agent = None
        budget = step_limits()["writer" if spec.id == self.terminal else "agent"]
        try:
            # Import model loader
            from vendor.agent_engine.src.models.model import get_model

            # Prepare model parameters
            model_params = {
                "max_tokens": spec.max_tokens,
                "temperature": spec.temperature
            }

            # Add device parameter if specified (for local models)
            if spec.device is not None:
                model_params["device"] = spec.device
                logger.info(f"Using device: {spec.device} for model {spec.model_id}")

            # Load the model
            model = get_model(spec.model_id, **model_params)

            from vendor.agent_engine.src.tools.research import make_tool

            tools_to_use = [make_tool(tool, self.output_dir, spec.id,
                                      self.task_root, self.task, self.terminal)
                            for tool in spec.tools
                            if spec.id == self.terminal or tool != 'research_probe_candidate']

            # Only the active public task may add its officially shipped modules.
            public_task = self.task
            authorized = ["json", "numpy", "numpy.random", "numpy.linalg", "math", "statistics"]
            if public_task == "graph":
                methods = Path(self.task_root) / "environment/methods/main"
                if str(methods) not in sys.path:
                    sys.path.insert(0, str(methods))
                if importlib.util.find_spec("gc_lib") is not None:
                    authorized.append("gc_lib")
            logger.info("CodeAgent task=%s max_steps=%s imports=%s", public_task or "bbo", budget, authorized)
            agent = CodeAgent(
                tools=tools_to_use,
                model=model.smolagents_model,
                max_steps=budget,
                additional_authorized_imports=authorized
            )

            # Build full prompt with context
            full_prompt = task

            if context and context.get('reports'):
                full_prompt += "\n\nContext from other agents:\n"
                for agent_id, report in context['reports'].items():
                    excerpt = str(report)[:7000]
                    full_prompt += f"\n--- {agent_id} ---\n{excerpt}\n"

            # Use agent.run() method (NOT direct model call)
            logger.info(f"Running {spec.agent_type} {spec.id} with model {spec.model_id}")

            # CodeAgent.run() returns the final answer string
            content = agent.run(full_prompt)

            # Convert to string if needed
            if not isinstance(content, str):
                content = str(content)

            hit_limit = reached_step_limit(agent, budget)
            if hit_limit:
                logger.warning("CodeAgent reached max_steps=%s agent=%s", budget, spec.id)
                # Smolagents can return a fallback API error as ordinary answer text.
                if model.last_request_error is not None:
                    raise model.last_request_error
            # Check if content is empty or None
            if not content or content.strip() == "":
                logger.warning(f"Agent {spec.id} returned empty content - treating as failure")
                return AgentResult(
                    agent_id=spec.id,
                    content="",
                    success=False,
                    error="Agent returned empty response - execution may have failed",
                    metadata=dict(agent_type=spec.agent_type, max_steps=budget, max_steps_reached=hit_limit)
                )

            logger.info(f"Agent {spec.id} completed successfully with {len(content)} chars")

            # Extract token usage from agent logs if available
            token_usage = self._extract_token_usage_from_agent(agent, spec.model_id)

            # Build metadata with token usage
            metadata = {
                'agent_type': spec.agent_type,
                'model_id': spec.model_id,
                'max_steps': budget,
                'max_steps_reached': hit_limit
            }

            # Add token usage if available
            if token_usage:
                metadata.update(token_usage)
                logger.info(f"Agent {spec.id} token usage: {token_usage.get('input_tokens', 0)} input, {token_usage.get('output_tokens', 0)} output")

            return AgentResult(
                agent_id=spec.id,
                content=content,
                success=True,
                metadata=metadata
            )

        except Exception as e:
            logger.error(f"Agent {spec.id} execution failed: {e}")
            import traceback
            traceback.print_exc()
            return AgentResult(
                agent_id=spec.id,
                content="",
                success=False,
                error=str(e),
                metadata=dict(model.get_cumulative_token_usage() if model is not None else {},
                              agent_type=spec.agent_type, max_steps=budget,
                              max_steps_reached=reached_step_limit(agent, budget, e),
                              error_type=type(getattr(model, 'last_request_error', None) or e).__name__)
            )

    def _extract_token_usage_from_agent(self, agent, model_id: str) -> Optional[Dict[str, int]]:
        """
        Extract token usage information from the model instance.

        Args:
            agent: The CodeAgent instance
            model_id: Model identifier to determine provider

        Returns:
            Dictionary with 'input_tokens', 'output_tokens', 'total_tokens' or None
        """
        try:
            # Try to get the model from the agent
            model = agent.model if hasattr(agent, 'model') else None
            if not model:
                logger.debug(f"No model found on agent for {model_id}")
                return None

            logger.debug(f"Model type: {type(model).__name__}")
            logger.debug(f"Model has parent: {hasattr(model, 'parent')}")
            logger.debug(f"Model has get_cumulative_token_usage: {hasattr(model, 'get_cumulative_token_usage')}")

            # The model object is actually a MockSmolagentsModel wrapper
            # We need to get the parent model instance which has the actual token tracking
            if hasattr(model, 'parent'):
                # This is our custom OpenAI/Anthropic model wrapper
                parent_model = model.parent
                logger.debug(f"Parent model type: {type(parent_model).__name__}")
                if hasattr(parent_model, 'get_cumulative_token_usage'):
                    usage = parent_model.get_cumulative_token_usage()
                    logger.debug(f"Got token usage from parent: {usage}")
                    return usage

            # For Bedrock models or other types, try to get token usage from model attributes
            if hasattr(model, 'get_cumulative_token_usage'):
                usage = model.get_cumulative_token_usage()
                logger.debug(f"Got token usage from model: {usage}")
                return usage

            logger.debug(f"No token usage method found for model {model_id}")
            return None

        except Exception as e:
            logger.warning(f"Failed to extract token usage from model: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None
