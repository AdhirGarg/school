import time
import logging
from functools import wraps

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("Class8Tutor")

def log_time(step_name: str):
    """Decorator to log the start, completion, and elapsed time of any function/node."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger.info(f"▶ START: {step_name}")
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                logger.info(f"✔ DONE : {step_name} ({elapsed:.2f}s)")
                return result
            except Exception as e:
                elapsed = time.perf_counter() - start
                logger.error(f"✖ FAIL : {step_name} after {elapsed:.2f}s -> {e}")
                raise
        return wrapper
    return decorator
