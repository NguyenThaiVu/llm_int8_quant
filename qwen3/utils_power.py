
import time
import threading
import torch
import pynvml

class PowerSampler:
    def __init__(self, gpu_id=0, interval=0.001):
        """
        interval: power sampling interval in seconds.
                  0.01 = 10 ms
        """
        pynvml.nvmlInit()

        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        self.interval = interval

        self.running = False
        self.samples = []
        self.timestamps = []

    def _sample(self):
        """
        
        """
        start_time = time.perf_counter()

        while self.running:
            # NVML returns milliwatts
            power_mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)
            power_w = power_mw / 1000.0

            t = time.perf_counter() - start_time

            self.timestamps.append(t)
            self.samples.append(power_w)

            time.sleep(self.interval)

    def start(self):
        self.samples = []
        self.timestamps = []

        self.running = True

        self.thread = threading.Thread(target=self._sample)
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join()

    def average_power(self):
        if len(self.samples) == 0:
            return 0.0

        return sum(self.samples) / len(self.samples)

    def energy(self):
        """
        Integrate power over time using trapezoidal integration.

        Power: W = J/s
        Energy: Joules
        """
        if len(self.samples) < 2:
            return 0.0

        energy_j = 0.0

        for i in range(1, len(self.samples)):
            dt = self.timestamps[i] - self.timestamps[i - 1]

            p_avg = (self.samples[i] + self.samples[i - 1]) / 2.0

            energy_j += p_avg * dt

        return energy_j
    
    
def measure_power(func, *args, n_warmup=1_000, n_iterations=100_000, unit='J'):
    """
    Measure GPU power, energy, and latency.

    Returns:
        energy_per_op: Average energy per operation in millijoules (mJ).
    """
    if n_iterations <= 0:
        raise ValueError("n_iterations must be positive")

    sampler = PowerSampler(interval=0.001)

    start_time = torch.cuda.Event(enable_timing=True)
    end_time = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        # Warm-up
        for _ in range(n_warmup):
            func(*args)

        torch.cuda.synchronize()

        # Measurement
        sampler.start()

        try:
            start_time.record()

            for _ in range(n_iterations):
                func(*args)

            end_time.record()
            end_time.synchronize()
        finally:
            sampler.stop()

    # Compute metrics
    total_time = start_time.elapsed_time(end_time) / 1000.0

    avg_power = sampler.average_power()
    total_energy = sampler.energy()

    energy_per_op = total_energy / n_iterations
    latency_per_op = total_time / n_iterations

    print("\n" + "─" * 56)
    print("                 BENCHMARK RESULTS")
    print(f"  {'Iterations':<28} {n_iterations:>18,}")
    print(f"  {'Samples':<28} {len(sampler.samples):>18,}")
    print(f"  {'Total time':<28} {total_time:>15.6f} s")
    print(f"  {'Latency / operation':<28} {latency_per_op * 1000:>15.4f} ms")
    print(f"  {'Average power':<28} {avg_power:>15.2f} W")
    print(f"  {'Total energy':<28} {total_energy:>15.4f} J")
    if unit == 'J':
        print(f"  {'Energy / operation':<28} {energy_per_op:>15.4f} J")
    elif unit == 'mJ':
        print(f"  {'Energy / operation':<28} {energy_per_op * 1000:>15.4f} mJ")
    print("─" * 56 + "\n")

    return energy_per_op
