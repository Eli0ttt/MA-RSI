"""
Runtime for executing MAS.
"""

import logging
from typing import Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from .spec import MasSpec
from vendor.agent_engine.src.topology.context import Context
from vendor.agent_engine.src.agents.spec import AgentResult
from vendor.agent_engine.src.agents.runners.base import BaseAgentRunner
logger = logging.getLogger(__name__)



class MasRuntime:
    """Runtime for executing multi-agent systems."""

    def __init__(self, mas_spec: MasSpec, runner: BaseAgentRunner):
        self.mas_spec = mas_spec
        self.runner = runner

    def run(self, task: str) -> tuple:
        """Execute the MAS on a given task.

        Args:
            task: The task/query to process

        Returns:
            Tuple of (final_result: str, metadata: dict) containing:
            - final_result: The final output from the MAS
            - metadata: Dictionary with 'input_tokens', 'output_tokens', etc.
        """
        logger.info("=" * 60)
        logger.info(f"Starting MAS: {self.mas_spec.name}")
        logger.info("=" * 60)

        # Initialize context
        context = Context(task=task)

        # Get execution order
        execution_order = self.mas_spec.get_execution_order()
        logger.info(f"Execution order: {execution_order}")

        # DAG Compiler: topology-driven execution for ALL configurations
        logger.info("Executing via DAG compiler")
        self._execute_dag(task, context)

        # Get final result
        final_agent_id = execution_order[-1]
        final_result = context.reports.get(final_agent_id, "No result")

        # Aggregate metadata from all executed agents
        metadata = self._aggregate_metadata_from_context(context)

        logger.info("=" * 60)
        logger.info(f"MAS Execution Completed: {self.mas_spec.name}")
        logger.info("=" * 60)

        return final_result, metadata

    def _execute_dag(self, task: str, context: Context):
        """DAG compiler: execute agents by topology levels with parallel support.

        This is the universal execution engine. It handles ANY combination
        of agent roles by reading the topology DAG. Agents are grouped into
        dependency levels and executed level-by-level, with parallel execution
        within each level when enabled.

        Args:
            task: Task to execute
            context: Execution context
        """
        levels = self.mas_spec.get_execution_levels()
        logger.info(f"DAG levels: {levels}")

        for level_idx, level in enumerate(levels):
            pending = [aid for aid in level if aid not in context.reports]
            if not pending:
                continue

            if (len(pending) > 1
                    and self.mas_spec.execution.parallel_workers):
                logger.info(f"Level {level_idx}: {pending} in parallel")
                self._execute_agents_parallel(pending, task, context)
            else:
                logger.info(f"Level {level_idx}: {pending} sequentially")
                for agent_id in pending:
                    self._execute_agent(agent_id, task, context)

    def _execute_agents_parallel(self, agent_ids: list, task: str, context: Context):
        """Execute agents in parallel using ThreadPoolExecutor.

        Generic parallel executor that works for any agent role.

        Args:
            agent_ids: List of agent IDs to execute in parallel
            task: Task to execute
            context: Execution context
        """
        with ThreadPoolExecutor(max_workers=len(agent_ids)) as executor:
            futures = {}
            for agent_id in agent_ids:
                agent_spec = self.mas_spec.agents[agent_id]
                future = executor.submit(self.runner.run, agent_spec, task, context.model_dump())
                futures[future] = agent_id
            completed = {}
            for future in as_completed(futures):
                agent_id = futures[future]
                try:
                    completed[agent_id] = future.result()
                except Exception as e:
                    completed[agent_id] = e
            for agent_id in agent_ids:
                try:
                    result = completed[agent_id]
                    if isinstance(result, Exception):
                        raise result
                    if not result.success:
                        raise RuntimeError(f"Agent {agent_id} failed: {result.error}")
                    context.add_report(agent_id, result.content, metadata=result.metadata)
                    logger.info(f"Agent {agent_id} completed successfully")
                except Exception as e:
                    logger.error(f"Agent {agent_id} failed: {e}")
                    context.add_report(agent_id, f"Error: {str(e)}")

    def _execute_agent(self, agent_id: str, task: str, context: Context):
        """Execute a single agent.

        Args:
            agent_id: Agent ID
            task: Task to execute
            context: Execution context
        """
        logger.info(f"Executing agent: {agent_id}")

        agent_spec = self.mas_spec.agents[agent_id]

        try:
            result: AgentResult = self.runner.run(
                agent_spec,
                task,
                context.model_dump()
            )

            # Check if agent execution failed
            if not result.success:
                error_msg = result.error or "Agent execution failed with unknown error"
                logger.error(f"Agent {agent_id} failed: {error_msg}")
                raise RuntimeError(f"Agent {agent_id} execution failed: {error_msg}")

            context.add_report(
                agent_id,
                result.content,
                metadata=result.metadata
            )

            logger.info(f"Agent {agent_id} completed successfully")

        except Exception as e:
            logger.error(f"Agent {agent_id} execution failed: {e}")
            context.add_report(agent_id, f"Error: {str(e)}")

    def _aggregate_metadata_from_context(self, context: Context) -> Dict[str, Any]:
        """Aggregate metadata (token usage) from all agents in the context.

        Args:
            context: Execution context with agent traces

        Returns:
            Dictionary with aggregated token usage statistics
        """
        total_input_tokens = 0
        total_output_tokens = 0
        total_thinking_tokens = 0
        total_api_calls = 0
        total_instance_cost = 0.0

        # Iterate through all trace entries to collect token usage
        for trace_entry in context.trace:
            if 'metadata' in trace_entry and trace_entry['metadata']:
                metadata = trace_entry['metadata']

                # Accumulate token counts
                if 'input_tokens' in metadata:
                    total_input_tokens += metadata.get('input_tokens', 0)
                if 'output_tokens' in metadata:
                    total_output_tokens += metadata.get('output_tokens', 0)
                if 'thinking_tokens' in metadata:
                    total_thinking_tokens += metadata.get('thinking_tokens', 0)

                # Handle OpenAI-style token names
                if 'prompt_tokens' in metadata:
                    total_input_tokens += metadata.get('prompt_tokens', 0)
                if 'completion_tokens' in metadata:
                    total_output_tokens += metadata.get('completion_tokens', 0)
                if 'reasoning_tokens' in metadata:
                    total_thinking_tokens += metadata.get('reasoning_tokens', 0)

                # Handle SWE-agent style model_stats
                if 'model_stats' in metadata and metadata['model_stats']:
                    model_stats = metadata['model_stats']
                    total_input_tokens += model_stats.get('tokens_sent', 0)
                    total_output_tokens += model_stats.get('tokens_received', 0)
                    total_api_calls += model_stats.get('api_calls', 0)
                    total_instance_cost += model_stats.get('instance_cost', 0.0)

        # Build aggregated metadata
        aggregated = {
            'input_tokens': total_input_tokens,
            'output_tokens': total_output_tokens,
            'total_tokens': total_input_tokens + total_output_tokens + total_thinking_tokens,
            'api_calls': total_api_calls,
            'instance_cost': total_instance_cost,
        }

        # Add thinking tokens if present
        if total_thinking_tokens > 0:
            aggregated['thinking_tokens'] = total_thinking_tokens

        return aggregated
