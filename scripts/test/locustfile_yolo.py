import sys
import os
import random
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from locust import HttpUser, task, between, events
from locust.runners import MasterRunner

_IMAGE_DIR = Path(os.environ.get(
    "TEST_IMAGE_DIR",
    "E:/biyesheji/runs/detect_rf_detr/gpu1_rfdetr_curriculum_stage2_global_recall_res832_ep25_bs2_ckpt1/saved_train_images/source"
))

_image_paths = []
_image_cache = {}

def _load_image_paths():
    global _image_paths
    if _IMAGE_DIR.exists():
        _image_paths = [p for p in _IMAGE_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        _image_paths.sort()
        print(f"[Locust] Found {len(_image_paths)} images in {_IMAGE_DIR}")
    else:
        _image_paths = []
        print(f"[Locust] WARNING: Image directory not found: {_IMAGE_DIR}")


_load_image_paths()


@events.init.add_listener
def on_locust_init(environment, **kwargs):
    if isinstance(environment.runner, MasterRunner):
        print(f"[Locust] Master initialized")
    else:
        print(f"[Locust] Worker initialized")


class YoloDetectionUser(HttpUser):
    wait_time = between(0.1, 0.5)

    def on_start(self):
        if not _image_paths:
            print("[User] No test images available, creating synthetic image")
            import numpy as np
            from PIL import Image
            import io
            img = Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            self._cached_bytes = buf.getvalue()
            self._cached_filename = "synthetic.jpg"
            return
        idx = random.randint(0, len(_image_paths) - 1)
        path = _image_paths[idx]
        if idx not in _image_cache:
            with open(path, "rb") as f:
                _image_cache[idx] = f.read()
        self._cached_bytes = _image_cache[idx]
        self._cached_filename = path.name

    @task(20)
    def detect_image(self):
        if not self._cached_bytes:
            return
        start_time = time.time()
        with self.client.post(
            "/detect",
            files={"file": (self._cached_filename, self._cached_bytes, "image/jpeg")},
            catch_response=True,
            timeout=60,
        ) as response:
            elapsed = (time.time() - start_time) * 1000
            if response.status_code == 200:
                data = response.json()
                data["_client_elapsed_ms"] = round(elapsed, 1)
                response.success()
            elif response.status_code == 500:
                response.failure(f"Server error: {response.text[:200]}")
            else:
                response.failure(f"HTTP {response.status_code}")

    @task(1)
    def health_check(self):
        with self.client.get("/health", catch_response=True, timeout=10) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Health check failed: {response.status_code}")


@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    print(f"\n{'='*60}")
    print(f"[Locust] Performance Test Starting")
    print(f"[Locust] Target: {environment.host}")
    print(f"[Locust] Images: {len(_image_paths)} available")
    print(f"{'='*60}\n")


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    print(f"\n{'='*60}")
    print(f"[Locust] Performance Test Complete")
    if environment.stats.total.num_requests > 0:
        total = environment.stats.total
        print(f"  Total Requests:    {total.num_requests}")
        print(f"  Failures:          {total.num_failures}")
        print(f"  Avg Response:      {total.avg_response_time:.1f} ms")
        print(f"  Min Response:      {total.min_response_time:.1f} ms")
        print(f"  Max Response:      {total.max_response_time:.1f} ms")
        print(f"  P50 Response:      {total.get_response_time_percentile(0.5):.1f} ms")
        print(f"  P95 Response:      {total.get_response_time_percentile(0.95):.1f} ms")
        print(f"  P99 Response:      {total.get_response_time_percentile(0.99):.1f} ms")
        print(f"  Requests/sec:      {total.total_rps:.2f}")
    print(f"{'='*60}\n")