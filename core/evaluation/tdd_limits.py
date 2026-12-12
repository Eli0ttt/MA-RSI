"""Run the official visible evaluator with its per-decision budget enforced."""
import signal
import sys
sys.path.insert(0, '/app')
import evaluate_visible
import selfcheck

original_load = evaluate_visible.load_solver

def load(path):
    solver = original_load(path)
    choose = solver.select_edge
    def alarm(signum, frame):
        raise TimeoutError("Five-second decision limit")
    def timed(observation):
        previous = signal.signal(signal.SIGALRM, alarm)
        signal.setitimer(signal.ITIMER_REAL, 5)
        try:
            return choose(observation)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    solver.select_edge = timed
    return solver

if __name__ == '__main__':
    evaluate_visible.load_solver = load
    selfcheck.main()
