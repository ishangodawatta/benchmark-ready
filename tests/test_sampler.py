"""The 1 Hz sampler: GPU readings carry the monotonic time they were read at."""

from benchmark_ready import energy, probe
from benchmark_ready.sampler import Sampler


class SmiStream:
    """A stand-in for `nvidia-smi -lms 1000`: each line read advances the clock."""

    def __init__(self, machine, lines):
        self.machine, self.lines = machine, lines

    @property
    def stdout(self):
        for line in self.lines:
            self.machine.t += 1.0
            yield line

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0


def test_gpu_reading_stamped_at_read_time(machine, prof, tmp_path):
    s = Sampler(machine, prof, str(tmp_path / "samples.jsonl"))
    machine.popen = lambda argv: SmiStream(machine, ["45, 30.5, 2100, 99, 5000, 0x4\n"])
    t_read = machine.t + 1.0
    s._read_smi()
    machine.t += 0.7  # the loop writes its record later
    rec = s.record(None)
    assert rec["gpu"]["power_draw"] == 30.5
    assert rec["gpu_mono"] == t_read and rec["mono"] == t_read + 0.7


def test_power_points_use_the_read_time_and_count_a_reading_once():
    samples = [
        {"mono": 10.6, "gpu_mono": 10.0, "gpu": {"power_draw": 10.0}},
        {"mono": 11.6, "gpu_mono": 10.0, "gpu": {"power_draw": 10.0}},  # same reading again
        {"mono": 12.6, "gpu_mono": 12.0, "gpu": {"power_draw": 30.0}},
        {"mono": 13.6, "gpu": {"power_draw": 30.0}},  # older records: write time
    ]
    assert energy.power_points(samples) == [(10.0, 10.0), (12.0, 30.0), (13.6, 30.0)]


def test_record_without_a_gpu_reading(machine, prof, tmp_path):
    s = Sampler(machine, prof, str(tmp_path / "samples.jsonl"))
    rec = s.record(None)
    assert rec["gpu_mono"] is None
    assert set(rec["gpu"]) == {f.replace(".", "_") for f in probe.GPU_SAMPLE_FIELDS}
    assert all(v is None for v in rec["gpu"].values())




def test_gpu_reading_carries_the_enforced_power_limit(machine, prof, tmp_path):
    s = Sampler(machine, prof, str(tmp_path / "samples.jsonl"))
    machine.popen = lambda argv: SmiStream(machine, ["45, 30.5, 2100, 99, 5000, 0x4, 40.00\n"])
    s._read_smi()
    assert s.record(None)["gpu"]["enforced_power_limit"] == 40.0
    machine.popen = lambda argv: SmiStream(machine, ["45, 30.5, 2100, 99, 5000, 0x4, [N/A]\n"])
    s._read_smi()
    assert s.record(None)["gpu"]["enforced_power_limit"] is None  # unreadable is null, not 0
