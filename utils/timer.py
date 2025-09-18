import time
from functools import wraps


def timer_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Function {func.__name__} took {elapsed_time:.4f} seconds to run.")
        return result

    return wrapper


def get_current_time():
    return time.strftime("%Y%m%d_%H%M_%S", time.localtime())


class Timer:
    def __init__(self):
        self.start_time = None
        self.elapsed_time = 0

    def start(self):
        if self.start_time is not None:
            print("Timer is already running.")
            return
        self.start_time = time.time()

    def get_elapsed_time(self):
        if self.start_time is None:
            print("Timer has not been started.")
            return
        end_time = time.time()
        return end_time - self.start_time

    def stop(self):
        self.elapsed_time = self.get_elapsed_time()
        self.start_time = None
        self.print_elapsed_time()

    def print_elapsed_time(self):
        hours = int(self.elapsed_time // 3600)
        minutes = int((self.elapsed_time % 3600) // 60)
        seconds = int(self.elapsed_time % 60)
        print(f"Total time: {hours}h {minutes}min {seconds}s.")

    def elapsed_time_stamping(self):
        self.elapsed_time = self.get_elapsed_time()
        self.print_elapsed_time()

    def get_elapsed_time_stamping(self):
        return self.get_elapsed_time()
