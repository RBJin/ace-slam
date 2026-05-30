import queue
import threading
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import torch


@dataclass
class FeatureQueueItem:
    t: int
    frame: Optional[Any] = None
    error: Optional[BaseException] = None
    traceback_text: Optional[str] = None


@dataclass
class CpuFrameQueueItem:
    t: int
    dataset_index: Optional[int] = None
    color: Optional[torch.Tensor] = None
    depth: Optional[torch.Tensor] = None
    ground_truth_pose: Optional[torch.Tensor] = None
    error: Optional[BaseException] = None
    traceback_text: Optional[str] = None


class FeaturePrefetcher:
    """Prefetch CPU RGB-D frames and GPU feature observations for the main SLAM loop."""

    def __init__(
        self,
        *,
        feature_cfg: Dict[str, Any],
        device: torch.device,
        rgbd_stream: Any,
        max_frames: int,
        load_observation: Callable[[int], Any],
        load_observation_from_tensors: Callable[..., Any],
    ):
        self.feature_cfg = feature_cfg
        self.device = device
        self.rgbd_stream = rgbd_stream
        self.max_frames = int(max_frames)
        self.load_observation = load_observation
        self.load_observation_from_tensors = load_observation_from_tensors

        self._feature_queue: Optional[queue.Queue] = None
        self._feature_queue_stop: Optional[threading.Event] = None
        self._feature_queue_thread: Optional[threading.Thread] = None
        self._cpu_frame_queue: Optional[queue.Queue] = None
        self._cpu_frame_thread: Optional[threading.Thread] = None
        self._feature_cuda_stream: Optional[torch.cuda.Stream] = None

    def enabled(self) -> bool:
        return int(self.feature_cfg.get("queue_size", 0)) > 0

    def cpu_queue_enabled(self) -> bool:
        return self.enabled() and int(self.feature_cfg.get("cpu_queue_size", 0)) > 0

    def cuda_stream_enabled(self) -> bool:
        return (
            self.device.type == "cuda"
            and bool(self.feature_cfg.get("cuda_stream", True))
            and torch.cuda.is_available()
        )

    def create_cuda_stream(self) -> Optional[torch.cuda.Stream]:
        if not self.cuda_stream_enabled():
            return None
        if self._feature_cuda_stream is not None:
            return self._feature_cuda_stream

        priority_name = str(self.feature_cfg.get("cuda_stream_priority", "low")).lower()
        priority = 0
        try:
            least_priority, greatest_priority = torch.cuda.Stream.priority_range()
        except Exception:
            least_priority, greatest_priority = torch.cuda.get_stream_priority_range()
        if priority_name == "high":
            priority = int(greatest_priority)
        elif priority_name == "low":
            priority = int(least_priority)
        self._feature_cuda_stream = torch.cuda.Stream(device=self.device, priority=priority)
        return self._feature_cuda_stream

    @contextmanager
    def cuda_stream_context(self):
        stream = self.create_cuda_stream()
        if stream is None:
            yield None
            return
        with torch.cuda.stream(stream):
            yield stream

    def start(self, start_t: int = 0) -> None:
        if not self.enabled() or self._feature_queue_thread is not None:
            return
        self._feature_queue = queue.Queue(maxsize=max(1, int(self.feature_cfg.get("queue_size", 2))))
        self._feature_queue_stop = threading.Event()

        if self.cpu_queue_enabled():
            self._cpu_frame_queue = queue.Queue(maxsize=max(1, int(self.feature_cfg.get("cpu_queue_size", 4))))
            self._cpu_frame_thread = threading.Thread(
                target=self._cpu_frame_queue_worker,
                args=(int(start_t),),
                name="aceslam-cpu-frame-loader",
                daemon=True,
            )
            self._cpu_frame_thread.start()

        self._feature_queue_thread = threading.Thread(
            target=self._feature_queue_worker,
            args=(int(start_t),),
            name="aceslam-gpu-feature-extractor",
            daemon=True,
        )
        self._feature_queue_thread.start()

    def stop(self) -> None:
        if self._feature_queue_stop is not None:
            self._feature_queue_stop.set()
        if self._cpu_frame_thread is not None:
            self._cpu_frame_thread.join(timeout=5.0)
        if self._feature_queue_thread is not None:
            self._feature_queue_thread.join(timeout=5.0)
        self._feature_queue_thread = None
        self._cpu_frame_thread = None
        self._feature_queue_stop = None
        self._feature_queue = None
        self._cpu_frame_queue = None
        self._feature_cuda_stream = None

    def get_observation(self, t: int):
        if not self.enabled() or self._feature_queue is None:
            return self.load_observation(t)
        item = self._feature_queue.get()
        if int(item.t) != int(t):
            raise RuntimeError(f"Feature queue returned frame {item.t}, expected {t}.")
        if item.error is not None:
            raise RuntimeError(item.traceback_text or str(item.error)) from item.error
        if item.frame is None:
            raise RuntimeError(f"Feature queue returned no frame for t={t}.")
        if item.frame.ready_event is not None:
            torch.cuda.current_stream(self.device).wait_event(item.frame.ready_event)
        return item.frame

    def _put_feature_queue_item(self, item: FeatureQueueItem) -> None:
        if self._feature_queue is None:
            return
        while self._feature_queue_stop is not None and not self._feature_queue_stop.is_set():
            try:
                self._feature_queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _put_cpu_frame_queue_item(self, item: CpuFrameQueueItem) -> None:
        if self._cpu_frame_queue is None:
            return
        while self._feature_queue_stop is not None and not self._feature_queue_stop.is_set():
            try:
                self._cpu_frame_queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _cpu_frame_queue_worker(self, start_t: int) -> None:
        assert self._feature_queue_stop is not None
        if not hasattr(self.rgbd_stream, "get_item_cpu"):
            self._put_cpu_frame_queue_item(
                CpuFrameQueueItem(
                    t=int(start_t),
                    error=RuntimeError("Dataset does not support get_item_cpu()."),
                    traceback_text="Dataset does not support get_item_cpu().",
                )
            )
            return
        for t in range(int(start_t), self.max_frames):
            if self._feature_queue_stop.is_set():
                break
            try:
                dataset_index, color, depth, gt_pose = self.rgbd_stream.get_item_cpu(t)
                item = CpuFrameQueueItem(
                    t=int(t),
                    dataset_index=int(dataset_index),
                    color=color,
                    depth=depth,
                    ground_truth_pose=gt_pose,
                )
            except BaseException as exc:
                item = CpuFrameQueueItem(t=int(t), error=exc, traceback_text=traceback.format_exc())
            self._put_cpu_frame_queue_item(item)
            if item.error is not None:
                break

    def _feature_queue_worker(self, start_t: int) -> None:
        assert self._feature_queue_stop is not None
        for t in range(int(start_t), self.max_frames):
            if self._feature_queue_stop.is_set():
                break
            try:
                with self.cuda_stream_context() as feature_stream:
                    if self._cpu_frame_queue is None:
                        frame = self.load_observation(t)
                    else:
                        cpu_item = self._cpu_frame_queue.get()
                        if int(cpu_item.t) != int(t):
                            raise RuntimeError(f"CPU queue returned frame {cpu_item.t}, expected {t}.")
                        if cpu_item.error is not None:
                            raise RuntimeError(cpu_item.traceback_text or str(cpu_item.error)) from cpu_item.error
                        if (
                            cpu_item.dataset_index is None
                            or cpu_item.color is None
                            or cpu_item.depth is None
                            or cpu_item.ground_truth_pose is None
                        ):
                            raise RuntimeError(f"CPU queue returned incomplete frame for t={t}.")
                        frame = self.load_observation_from_tensors(
                            t,
                            cpu_item.dataset_index,
                            cpu_item.color,
                            cpu_item.depth,
                            cpu_item.ground_truth_pose,
                            non_blocking=True,
                        )
                    if feature_stream is not None:
                        frame.ready_event = torch.cuda.Event()
                        frame.ready_event.record(feature_stream)
                item = FeatureQueueItem(t=int(t), frame=frame)
            except BaseException as exc:
                item = FeatureQueueItem(t=int(t), error=exc, traceback_text=traceback.format_exc())
            self._put_feature_queue_item(item)
            if item.error is not None:
                break
