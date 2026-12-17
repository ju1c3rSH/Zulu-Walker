# AI 推理层架构执行 SPEC（v2：ModelManager + TaskInterface）

> 状态：`[Draft / 待评审落地]`
> 适用范围：Zulu-Walker 全平台（`maixcam2` / `maixcam1` / `linux` / `mock`）
> 上游 API 参考：`F:\MaixPy-main`、`F:\MaixCDK\components\nn\include\`、`F:\MaixCDK\components\vision\include\`

---

## 1. 目标、边界与定位

### 1.1 解决的问题
本 SPEC 用于替代当前仓库中两套割裂的实现：
- **旧直连后端**：`framework/hal/platforms/maixcam2/ai.py`（`MaixCam2AI`）、`maixcam1/ai.py`（`MaixCam1AI`）——各自维护注册表、缺少并发安全点、输入格式硬编码、不支持预载且与桌面后端行为不一致。
- **v1 重型抽象**：`docs/architecture/inference/`（13 篇文档）与 `AIFacade`——把端到端黑盒（`maix.nn`）强行塞进张量接口（`InferenceEngine`），并把模型管理与所有任务动词绑死在 `AIInference` 胖协议上。

### 1.2 设计原则
1. **轻量与正交**：`ModelManager` 只管生命周期/切换/并发/健康；`TaskInterface` 只管单一任务推理；两者不互相渗透。
2. **双轨汇合**：不在“张量算子层”强行统一，而在**任务接口层（`TaskInterface`）**汇合：
   - **轨道 A（端到端后端）**：`maix.nn` 等厂商任务 SDK 直接实现 `TaskInterface`，不经过张量预处理/后处理管线。
   - **轨道 B（张量管线后端）**：`onnxruntime` / `ncnn` / `rknn_lite` 走 `Preprocess -> TensorEngine -> Postprocess`，复用现有 `framework/inference/ops.py` 与 `engines/`。
3. **输入统一、输出标准**：统一输入为 `FramePacket`（支持零拷贝原生帧与多颜色序惰性视图），统一输出为 `InferResult[T]`。
4. **显式选型，不静默降级**：配置指定的后端或模型族不兼容时在启动/加载期立即失败；不提供 `auto` 候选链，不把未知模型族回退到通用 `NN` 类。

### 1.3 Non-Goals（明确不做）
- 不做跨引擎同一帧的多路仲裁或动态热更新（模型更换在 `safe_point` 切换）。
- 不在核心 AI 层放置具体比赛业务规则（如 `MIN_AREA`、`MAX_AREA`、`filter_detections` 属于业务模块 `modules/`）。
- 不在运行时框架内做模型离线转换（`onnx -> .mud/.rknn` 仍为离线步骤）。
- 不在核心协议里预埋未使用的任务方法（分割、姿态、LLM 按需以独立 `TaskInterface` 子协议扩展）。

### 1.4 推荐模块布局

```text
framework/ai/                        # 轻量 AI 内核（平台无关，可无固件单测）
├── __init__.py
├── types.py                         # FramePacket, ModelMeta, InferResult, Detection, ClassScore, AIError, E_*
├── tasks.py                         # TaskInterface, DetectorTask, ClassifierTask
├── config.py                        # ModelSpec, BackendConfig, 配置解析与校验
├── manager.py                       # ModelManager, ManagedDetector / ManagedClassifier
└── backends/
    ├── __init__.py                  # BACKEND_REGISTRY: backend_id -> builder
    ├── maix_nn.py                   # 轨道 A：MaixPy/MaixCDK 端到端适配（惰性 import maix.*）
    └── tensor.py                    # 轨道 B：张量管线适配（复用 framework/inference/ops.py + engines/）
```

> 说明：`framework/inference/ops.py` 与 `framework/inference/engines/{onnxruntime,ncnn,devices,version}.py` 直接复用，无需重写。

---

## 2. 核心数据结构规范（`types.py`）

### 2.1 `FramePacket`（跨平台图像输入信封）

解决“MaixCAM 原生为 `maix.image.Image(RGB888)`，桌面 OpenCV 为 `np.ndarray(BGR)`，盲目切片翻转导致非连续内存与隐式拷贝”的问题。

```python
ColorOrder = Literal["rgb", "bgr", "gray"]

@dataclass(slots=True)
class FramePacket:
    """单帧采集的多视图信封。

    约定：
    1. 生命周期仅限单次流水线帧处理，禁止跨帧缓存本对象（native 可能指向复用 DMA 缓冲）。
    2. data 必须与 color 声明一致；当 native 存在时，data 应优先为零拷贝只读/共享视图。
    """
    data: np.ndarray
    color: ColorOrder = "bgr"
    native: Any = None
    frame_id: int = 0
    timestamp_ns: int = 0
    _views: dict[tuple[ColorOrder, bool], np.ndarray] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def size(self) -> tuple[int, int]:
        """返回 (width, height)；无效帧返回 (0, 0)。"""
        ...

    def as_numpy(self, target_color: ColorOrder = "bgr", *, contiguous: bool = True) -> np.ndarray:
        """按需返回指定颜色序的 uint8 numpy 数组；已满足条件时 O(1) 零拷贝返回。"""
        ...

    @classmethod
    def coerce(cls, frame: "FramePacket | np.ndarray", *, default_color: ColorOrder = "bgr") -> "FramePacket":
        """兼容入口：若传入裸 ndarray，包装为 FramePacket。"""
        ...
```

**转换规则**：
1. 若 `self.color == target_color` 且（`not contiguous` 或 `self.data.flags["C_CONTIGUOUS"]`），直接返回 `self.data`（零拷贝）。
2. 若存在缓存键 `(target_color, contiguous)`，直接返回缓存结果（同帧多下游复用不重复转）。
3. 颜色转换使用 `cv2.cvtColor`（输出天然 C 连续）：
   - `"rgb" <-> "bgr"`：`cv2.COLOR_RGB2BGR` / `cv2.COLOR_BGR2RGB`
   - `"rgb"/"bgr" -> "gray"`：`cv2.COLOR_RGB2GRAY` / `cv2.COLOR_BGR2GRAY`
   - `"gray" -> "rgb"/"bgr"`：`cv2.COLOR_GRAY2RGB` / `cv2.COLOR_GRAY2BGR`
   - 禁止使用 `[:, :, ::-1]` 作为跨 C++ 接口的返回值，因为负步长视图不满足 `C_CONTIGUOUS`。
4. 仅要求连续而颜色一致时，使用 `np.ascontiguousarray(self.data)`。

### 2.2 `ModelMeta`（不可变模型元信息）

挂在每个已加载的 `TaskInterface` 实例上，与该实例强绑定，消灭全局 `ai.labels` 切换竞态。

```python
@dataclass(frozen=True, slots=True)
class ModelMeta:
    name: str                        # 注册名 (nick_name)
    task: str                        # "detect" | "classify" | ...
    family: str                      # "yolo11" | "yolov8" | "yolov5" | "classifier" | "hand_landmarks" | ...
    backend: str                     # "maix_nn" | "onnxruntime" | "ncnn" | "rknn_lite"
    input_size: tuple[int, int]      # (width, height)，非视觉任务可为 (0, 0)
    labels: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)
```

### 2.3 标准任务输出载荷

**统一坐标与数值约定**：
- 所有边界框 `(x, y, w, h)` 均为**输入原帧像素坐标系**下的整数左上角坐标与宽高（`x >= 0, y >= 0` 或按实际投影裁剪语义一致），后端必须在返回前自行还原 letterbox / crop / stretch 缩放。
- `score` 归一化到 `[0.0, 1.0]`。
- `label` 由任务后端在构造输出时按 `meta.labels[class_id]` 填充（越界时回退为 `""` 而不崩溃）。

```python
@dataclass(frozen=True, slots=True)
class Keypoint:
    x: float
    y: float
    score: float = 0.0
    id: int = -1

@dataclass(frozen=True, slots=True)
class Detection:
    x: int
    y: int
    w: int
    h: int
    class_id: int
    score: float
    label: str = ""
    angle: float | None = None                 # 旋转框（度/弧度按任务约定，无则为 None）
    keypoints: tuple[Keypoint, ...] = ()       # Pose / Landmarks

@dataclass(frozen=True, slots=True)
class ClassScore:
    class_id: int
    score: float
    label: str = ""
```

> 说明：不再保留 `Detection` 中的 `mask_index`、`seg_mask`、`mask_stats` 混杂字段；若未来引入实例分割，单独定义 `SegDetection` 或 `SegmentResult` 与 `SegmentTask`。

### 2.4 `InferResult[T]`（标准推理输出信封）

```python
@dataclass(frozen=True, slots=True)
class InferResult(Generic[T]):
    ok: bool
    data: T
    model: str
    latency_ms: float = 0.0
    error_code: str = ""
    error_message: str = ""

    @classmethod
    def success(cls, data: T, *, model: str, latency_ms: float = 0.0) -> "InferResult[T]":
        return cls(ok=True, data=data, model=model, latency_ms=latency_ms)

    @classmethod
    def failure(
        cls, empty: T, *, model: str, error_code: str, error_message: str, latency_ms: float = 0.0
    ) -> "InferResult[T]":
        return cls(
            ok=False,
            data=empty,
            model=model,
            latency_ms=latency_ms,
            error_code=error_code,
            error_message=error_message,
        )
```

**核心语义**：
- `ok=True, data=()`：推理成功，当前画面无目标。
- `ok=False, data=(), error_code="E_INFER_FAILED"`：本帧推理或输入转换失败。

### 2.5 健康与统计结构

```python
@dataclass(frozen=True, slots=True)
class ModelStats:
    name: str
    backend: str
    infer_count: int = 0
    infer_avg_ms: float = 0.0
    infer_fps: float = 0.0
    error_count: int = 0
    last_error_code: str = ""
    load_ms: float = 0.0

@dataclass(frozen=True, slots=True)
class ManagerHealth:
    active_model: str
    state: str                       # "empty" | "ready" | "degraded"
    degraded: bool
    error_count: int
    last_error_code: str
    loaded_models: tuple[str, ...]
```

---

## 3. 任务接口与管理器接口规范（`tasks.py` / `manager.py`）

### 3.1 `TaskInterface` 协议族

```python
@runtime_checkable
class TaskInterface(Protocol):
    @property
    def meta(self) -> ModelMeta: ...
    def warmup(self) -> None: ...
    def close(self) -> None: ...

@runtime_checkable
class DetectorTask(TaskInterface, Protocol):
    def detect(
        self,
        frame: FramePacket | np.ndarray,
        *,
        conf_th: float = 0.3,
        iou_th: float = 0.4,
    ) -> InferResult[tuple[Detection, ...]]: ...

@runtime_checkable
class ClassifierTask(TaskInterface, Protocol):
    def classify(
        self,
        frame: FramePacket | np.ndarray,
        *,
        top_k: int = 5,
    ) -> InferResult[tuple[ClassScore, ...]]: ...
```

### 3.2 `ModelManager` 公开接口

```python
class ModelManager:
    def __init__(self, *, switch_timeout_ms: int = 2000) -> None: ...

    # 注册表管理（纯配置登记，不触发 IO / 加载）
    def register(self, spec: ModelSpec) -> None: ...
    def unregister(self, name: str) -> None: ...

    # 生命周期与切换
    def preload(self, budget_ms: int | None = None) -> None: ...
    def switch(self, name: str) -> None: ...
    def unload(self, name: str | None = None) -> None: ...
    def close(self) -> None: ...

    # 任务执行与代理
    @contextmanager
    def use(self, task_type: type[TTask]) -> Iterator[TTask]: ...
    def bind_detector(self) -> DetectorTask: ...
    def bind_classifier(self) -> ClassifierTask: ...

    # 状态与可观测性
    @property
    def models(self) -> tuple[str, ...]: ...
    @property
    def active_model(self) -> str: ...
    @property
    def active_meta(self) -> ModelMeta | None: ...
    def health(self) -> ManagerHealth: ...
    def stats(self, name: str | None = None) -> dict[str, ModelStats]: ...
```

**关键语义约束**：
1. `register(spec)` 仅校验配置合法性并登记到注册表；重复注册同名模型且该模型已加载时，必须抛 `ModelConfigError(E_MODEL_CONFLICT)`（或先 `unregister`）。
2. `preload()` 在启动期主线程**串行**加载所有 `spec.preload == True` 的模型：
   - 任一预载失败（非预算耗尽）**立即抛异常终止启动**，不允许静默吞掉错误；
   - 若配置了 `budget_ms` 且累计耗时超出预算，停止后续预载并记录 `WARNING`，不影响已加载模型和 `active` 模型。
3. `switch(name)`：
   - 若目标已处于 `READY`，在锁保护下 O(1) 交换 `_active_name` 指针（无需等待在途推理）；
   - 若目标未加载，先在 `_load_lock` 内等待所有在途推理归零（最多 `switch_timeout_ms`，超时抛 `SwitchTimeoutError`），再加载目标模型并切换；
   - 默认策略为**切换不自动卸载其他已预载模型**（保持 O(1) 热切），释放内存需显式调 `unload(name)`。
4. `use(task_type)`：
   - 若无 active 模型：抛 `AIError(E_MODEL_NOT_LOADED)`（注：通过 `bind_detector().detect()` 调用时，捕获 `E_MODEL_NOT_LOADED` 并转为 `InferResult.failure(...)` 记入降级状态，不崩溃视觉主循环）；
   - 若 active 模型不满足 `isinstance(task, task_type)`：硬抛 `TaskUnsupportedError(E_TASK_UNSUPPORTED)`；
   - 进入上下文时 `_inflight += 1`，退出时 `_inflight -= 1` 并通知等待的 `switch()` / `unload()`。
5. `bind_detector()` 返回 `ManagedDetector(manager)`，实现 `DetectorTask` 协议：每次 `detect()` 内部走 `with manager.use(DetectorTask)`，捕获单帧运行期异常并自动记录统计、返回 `InferResult.failure(...)`；若遇到配置/契约硬错误（`TaskUnsupportedError`、`ContractError`）则透传抛出。

---

## 4. 错误码与异常分级体系

### 4.1 异常类层次

```python
class AIError(Exception):
    code: str = E_INFER_FAILED
    def __init__(self, message: str, code: str = "") -> None: ...

class ModelConfigError(AIError):      # 配置/契约/后端不可用（硬失败）
    code = E_MODEL_TYPE_UNSUPPORTED

class ManifestError(ModelConfigError):  # Manifest 缺失或字段不合法（硬失败）
    code = E_CONTRACT_MISSING

class ModelLoadError(AIError):        # 文件缺失或底层加载失败（硬失败）
    code = E_MODEL_LOAD_FAILED

class ContractError(AIError):         # 输出布局/维数与声明不符（硬失败）
    code = E_OUTPUT_LAYOUT_MISMATCH

class TaskUnsupportedError(ModelConfigError):  # 请求的任务协议不被当前模型支持（硬失败）
    code = E_TASK_UNSUPPORTED

class SwitchTimeoutError(AIError):    # 切换等待在途推理超时
    code = E_SWITCH_TIMEOUT
```

### 4.2 完整错误码规范表（11 项，无未定义项）

| 错误码 | 异常类 | 分级 | 触发时机 | 标准行为 |
|---|---|---|---|---|
| `E_BACKEND_UNAVAILABLE` | `ModelConfigError` | 配置硬失败 | 指定 backend 未注册或依赖库不可导入 | 启动/加载期抛异常 |
| `E_CONTRACT_MISSING` | `ManifestError` | 契约硬失败 | 缺必要 manifest / MUD 声明或字段不合法 | 注册/加载期抛异常 |
| `E_MODEL_TYPE_UNSUPPORTED` | `ModelConfigError` | 配置硬失败 | 未知模型族或后端不支持该模型族 | 加载期抛异常 |
| `E_MODEL_CONFLICT` | `ModelConfigError` | 配置硬失败 | 未卸载/注销即重复注册同名模型 | 注册期抛异常 |
| `E_MODEL_LOAD_FAILED` | `ModelLoadError` | 加载硬失败 | 模型/权重文件不存在、无权限或底层初始化失败 | 加载/预载期抛异常 |
| `E_TASK_UNSUPPORTED` | `TaskUnsupportedError` | 契约硬失败 | 请求 `DetectorTask` 但当前是分类模型等 | `use()` / 推理调用期硬抛 |
| `E_OUTPUT_LAYOUT_MISMATCH` | `ContractError` | 契约硬失败 | 张量输出维度/形状与标签或声明不符 | 加载或解码期硬抛 |
| `E_SWITCH_TIMEOUT` | `SwitchTimeoutError` | 并发硬失败 | `switch()` / `unload()` 等待在途推理超时 | 切换期抛异常，保持旧 active |
| `E_MODEL_NOT_LOADED` | `AIError` | 运行期状态 | 无 active 模型时执行推理或未知 model_name | `use()` 抛；`bind_*()` 返回 `InferResult(ok=False)` |
| `E_INVALID_INPUT` | `AIError` | 运行期单帧失败 | 帧为空、尺寸为 0、通道数不支持 | 单帧返回 `InferResult(ok=False)` + 计数降级 |
| `E_INFER_FAILED` | `AIError` | 运行期单帧失败 | 底层推理调用抛出运行时异常 | 单帧返回 `InferResult(ok=False)` + 计数降级 |

> **核心分级规则**：凡**契约、配置、任务不匹配**问题一律抛异常（防止静默产出错误框）；凡**单帧输入损坏或 NPU/Runtime 瞬时异常**一律返回 `InferResult.failure(...)`，累加 `error_count` 并置 `degraded=True`，下一次成功推理自动清除 `degraded` 与 `error_count`。

---

## 5. 状态机规范

### 5.1 单模型槽位状态机（Slot Lifecycle）

```mermaid
stateDiagram-v2
    [*] --> UNLOADED : register()
    UNLOADED --> LOADING : preload() / switch()
    LOADING --> READY : backend build + warmup ok
    LOADING --> FAILED : ModelLoadError / ConfigError
    FAILED --> LOADING : retry switch()
    READY --> UNLOADING : unload() / unregister() [inflight==0]
    UNLOADING --> UNLOADED : task.close()
    UNLOADED --> [*] : unregister()
```

| 当前状态 | 事件 | 守卫条件 | 动作 | 目标状态 |
|---|---|---|---|---|
| `UNLOADED` | `switch` / `preload` | 槽位锁已持有 | 创建后端实例，可选 `warmup()`，记录 `load_ms` | `READY` |
| `LOADING` | 异常发生 | `AIError` / OS 错误 | 清理半初始化资源，释放锁，重抛异常 | `FAILED` |
| `READY` | `unload` | 本槽位 `inflight == 0` | 调用 `task.close()`，清空实例引用 | `UNLOADED` |
| `UNLOADED` | `unregister` | 非 active | 从 `_entries` 移除 | 终止 |

### 5.2 `ModelManager` 并发安全点状态机

```mermaid
stateDiagram-v2
    [*] --> IDLE : init
    IDLE --> INFERRING : use() enter [inflight=1]
    INFERRING --> INFERRING : use() enter/exit [inflight > 0]
    INFERRING --> IDLE : use() exit [inflight == 0]
    IDLE --> SWITCHING : switch(unloaded) / unload(active)
    INFERRING --> WAITING_QUIESCENCE : switch(unloaded) / unload(active)
    WAITING_QUIESCENCE --> SWITCHING : condition notified [inflight == 0]
    WAITING_QUIESCENCE --> INFERRING : timeout [E_SWITCH_TIMEOUT]
    SWITCHING --> IDLE : load & swap pointer done
```

**并发不变量**：
- **指针热切换**：`switch(name)` 若目标已为 `READY`，只需短持有 `_state_lock` 原子替换 `_active_name`，**不阻塞正在使用旧模型的 `inflight` 推理**（旧任务对象在所有引用归还前不得 `close()`）。
- **加载/卸载排他**：只有当目标尚未加载或需要卸载正在使用的实例时，才进入 `WAITING_QUIESCENCE` 等待 `_inflight == 0`，且在 `_load_lock` 串行化。
- **超时保护**：等待超过 `switch_timeout_ms` 必须抛 `SwitchTimeoutError(E_SWITCH_TIMEOUT)`，且**不破坏当前的 `_active_name`**。

### 5.3 健康状态机（Health）

```mermaid
stateDiagram-v2
    [*] --> EMPTY : init
    EMPTY --> READY : first switch() ok
    READY --> DEGRADED : runtime frame failure [ok=False]
    DEGRADED --> DEGRADED : subsequent failure [error_count += 1]
    DEGRADED --> READY : any successful infer [error_count=0, last_error_code=""]
    READY --> EMPTY : unload active
    DEGRADED --> EMPTY : unload active
```

---

## 6. 跨平台图像输入与 MaixPy 兼容规范

### 6.1 平台采集侧输出约定

| 平台 | Camera 实现 | 产出 `FramePacket` | 是否拷贝 |
|---|---|---|---|
| `maixcam2` | `MaixCam2Camera` | `FramePacket(data=image2cv(raw, ensure_bgr=False, copy=False), color="rgb", native=raw)` | 零拷贝（消除原 `[:, :, ::-1]`） |
| `maixcam1` | `MaixCam1Camera` | 同上（`native=raw`，`color="rgb"` 或实际格式） | 零拷贝 |
| `linux` / 桌面 | `LinuxCamera` | `FramePacket(data=bgr_frame, color="bgr", native=None)` | 无额外拷贝 |
| `mock` | `MockCamera` | `FramePacket(data=bgr_frame, color="bgr", native=None)` | 无额外拷贝 |

### 6.2 MaixPy (`maix.nn` / `maix.image`) 兼容规范（核对自 `F:\MaixCDK` 与 `F:\MaixPy-main`）

1. **族识别与构造函数表**
   - 优先级：配置显式 `family`（若非 `"auto"`） > `MUD [extra] model_type`。
   - 严格映射，禁止回退到 `maix.nn.NN`：
     - `"yolo11"` → `maix.nn.YOLO11(path, dual_buff=...)`
     - `"yolov8"` → `maix.nn.YOLOv8(path, dual_buff=...)`
     - `"yolov5"` → `maix.nn.YOLOv5(path, dual_buff=...)`
     - `"classifier"` → `maix.nn.Classifier(path, dual_buff=...)`
     - `"hand_landmarks"` → `maix.nn.HandLandmarks(path)`（**不得传 `dual_buff`**，C++ 构造函数无此参数）
   - 若构造与 `MUD [extra] model_type` 不一致，`YOLO11` / `YOLOv5` / `Classifier` C++ 构造期会直接返回 `ERR_ARGS` 并抛出异常，由适配器转为 `ModelConfigError(E_MODEL_TYPE_UNSUPPORTED)` 或 `ModelLoadError(E_MODEL_LOAD_FAILED)`。

2. **输入格式自动对齐（取代硬编码 RGB/BGR）**
   - 模型加载后读取 `expected_fmt = model.input_format()`（`FMT_RGB888` / `FMT_BGR888` / `FMT_GRAYSCALE`）。
   - `_to_maix_image(packet: FramePacket, expected_fmt)` 执行顺序：
     1. 若 `packet.native` 存在且 `packet.native.format() == expected_fmt`：直接返回 `packet.native`（零拷贝）。
     2. 若 `packet.native` 存在但格式不同：返回 `packet.native.to_format(expected_fmt)`。
     3. 否则取 `arr = packet.as_numpy(expected_color, contiguous=True)`，调用 `maix.image.cv2image(arr, bgr=(expected_fmt == FMT_BGR888), copy=False)`；**必须在 Python 作用域保持 `arr` 引用直到 `model.detect(...)` 返回**，确保 C++ 指针不悬空。

3. **`dual_buff` 策略与预热（Warmup）**
   - `dual_buff` 为模型配置项（MaixCAM1 默认 `False`，MaixCAM2 可显式配置 `True` 或 `False`）。
   - 已知固件行为：`dual_buff=True` 时，加载后第一次推理因双缓冲流水线尚未填充会返回空列表，且每次调用输出上一帧结果（1 帧延迟）。
   - `warmup()` 动作：构造一张尺寸为 `(model.input_width(), model.input_height())`、格式为 `model.input_format()` 的真实 `maix.image.Image` 执行 1 次 `detect/classify`，用于消除首帧空状态与 NPU 首次页分配抖动（禁止传空/零尺寸帧）。

4. **`detect()` / `classify()` 参数与输出转换**
   - `YOLO11` / `YOLOv8`：调用 `model.detect(img, conf_th=conf_th, iou_th=iou_th, fit=fit_enum)`。
   - `YOLOv5`：调用 `model.detect(img, conf_th=conf_th, iou_th=iou_th, fit=fit_enum)`（注意 `YOLOv5` 无 `keypoint_th` 参数）。
   - 返回后强制二次过滤 `obj.score >= conf_th`（兼容固件阈值未完全生效的情况）。
   - `Object.points` 转换严格按族查 `_KEYPOINT_LAYOUTS`（`yolo11`/`yolov8`/`yolov5`: `(0, 2)`，`hand_landmarks`: `(8, 3)`；与 `F:\MaixCDK` 源码一致），不匹配时抛 `ContractError(E_OUTPUT_LAYOUT_MISMATCH)`，不猜步长。
   - 若固件 `maix` 模块不可导入（如桌面开发环境），仅在实例化 `MaixNnRunner` 时抛 `ModelConfigError(E_BACKEND_UNAVAILABLE)`，允许上层模块与单测正常导入。

---

## 7. 双轨后端接口规范（`backends/`）

所有后端只需向 `ModelManager` 暴露一个统一的构造器签名：

```python
BackendBuilder = Callable[[ModelSpec], TaskInterface]
```

| 后端 ID | 轨道 | 接受的模型配置 | 产出的 Task |
|---|---|---|---|
| `maix_nn` | 轨道 A（端到端） | `.mud` 原生路径（**无需** `manifest.yaml`，可选附带） | `DetectorTask` / `ClassifierTask` |
| `onnxruntime` | 轨道 B（张量管线） | `manifest.yaml` + `.onnx` | `DetectorTask`（可扩展 `ClassifierTask`） |
| `ncnn` | 轨道 B（张量管线） | `manifest.yaml` + `.param` + `.bin` | `DetectorTask` |
| `rknn_lite` | 轨道 B（张量管线） | `manifest.yaml` + `.rknn` | `DetectorTask` |

> **关键简化**：轨道 B 内部继续复用 `framework/inference/ops.py`（`resize_frame`、`normalize_*`、`decode_yolo`）与 `engines/`（`OnnxRuntimeEngine`、`NcnnEngine`），但把它们封装在 `backends/tensor.py` 内部，不再暴露伪造 `maix_nn` 的能力。

---

## 8. 配置 Schema 规范（`project_config.yaml` & `manifest.yaml`）

### 8.1 主配置 `ai:` 段 Schema

```yaml
ai:
  backend: "maix_nn"                 # 必填（兼容旧字段名 engine）："maix_nn" | "onnxruntime" | "ncnn" | "rknn_lite"
  switch_timeout_ms: 2000            # 可选，默认 2000，必须 > 0
  preload_budget_ms: 3000            # 可选，默认 None（无总预算上限）
  runtime:                           # 可选，后端级部署参数（透传给对应后端）
    # maix_nn 示例:
    dual_buff: false
    fit: "contain"                   # "contain" | "cover" | "fill"
    # onnxruntime 示例:
    # providers: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    # fallback: "forbid"
    # ncnn 示例:
    # device: "vulkan"
    # vulkan_device: "auto"

  models:                            # 必填列表（允许为空列表表示无可用模型）
    - name: "steelball"              # 必填（兼容旧字段名 nick_name）
      task: "detect"                 # 可选，默认 "detect"
      model: "/root/models/steelball_1280x352/steelball_1280x352.mud"  # 必填
      manifest: ""                   # 轨道 B 必填；轨道 A (maix_nn) 可省略
      family: "auto"                 # 可选，默认 "auto"（从 manifest 或 .mud 读取）
      preload: true                  # 可选，默认 false
      warmup: false                  # 可选，默认 false
      params:                        # 可选，任务默认推理参数
        conf_th: 0.3
        iou_th: 0.4
      runtime: {}                    # 可选，覆盖顶层 ai.runtime

  active: "steelball"                # 可选，启动后激活的模型 name
```

### 8.2 张量后端精简 `manifest.yaml` Schema（仅保留运行时必需契约）

兼容现有 `schema_version: 3` 格式，但运行时解析器**只强制校验当前选用后端的运行契约**，忽略 `build` 离线配方段：

```yaml
schema_version: 3
name: steelball
family: yolo11
task: detect                         # 可选，默认 detect

input:
  frame: { color: rgb, dtype: uint8, layout: hwc }
  size: [1280, 352]
  resize: { mode: letterbox, value: 114 }
  norm: { scale: 0.00392156862745098, mean: [0, 0, 0], std: [1, 1, 1] }

labels: [steelball]                  # 或 labels_file: labels.txt

artifacts:
  onnxruntime:
    file: steelball_1280x352.onnx
    decoder: "yolo.raw"              # 对应原 wrapper，默认 "yolo.raw"
    decoder_params: { output_layout: auto, score_activation: none }
    preprocess: { resize: framework, norm: framework, formula: yolo }
    io:
      inputs: { image: "images" }
      outputs: { pred: "output0" }
```

### 8.3 配置校验规则表

| 字段 | 校验规则 | 失败错误码 |
|---|---|---|
| `ai.backend`（或 `ai.engine`） | 非空字符串，且存在于 `BACKEND_REGISTRY` | `E_BACKEND_UNAVAILABLE` |
| `ai.models[].name` | 非空且在 `models` 中唯一 | `E_MODEL_CONFLICT` |
| `ai.models[].model` | 文件存在且可读 | `E_MODEL_LOAD_FAILED` |
| `ai.models[].manifest` | 轨道 B 必填且满足 Schema；轨道 A 可省略 | `E_CONTRACT_MISSING` |
| `ai.active` | 若非空，必须在 `models` 中存在 | `E_MODEL_TYPE_UNSUPPORTED` |

---

## 9. 迁移与落地路线（4 步收敛）

| 阶段 | 交付内容 | 兼容性与验证方式 |
|---|---|---|
| **M1：核心契约与 Manager** | 实现 `framework/ai/{types,tasks,config,manager}.py` | 纯 Python + numpy 桌面单测全覆盖（状态机、超时、`InferResult`、错误码） |
| **M2：MaixPy 后端 + 零反转输入** | 实现 `backends/maix_nn.py`；改造 `MaixCam2Camera` / `MaixCam1Camera` 产出 `FramePacket(color="rgb", native=raw)` | 桌面 mock `maix` 单测 + MaixCAM2 真机推理等价性与耗时回归（验证淘汰 `MaixCam2AI`） |
| **M3：张量管线后端接入** | 实现 `backends/tensor.py`，桥接现有 `ops.py` 与 `engines/{onnxruntime,ncnn}`；删除 `engines/maix_nn.py` 与 `End2endDetAPI` 特例 | 桌面 `configs/project_config.desktop.yaml` 跑通摄像头与黄金帧集对比 |
| **M4：业务层与 HAL 清理** | `Machine.create()` 装配 `ModelManager`；`AIInferenceProcessor` 与 `VisionManager` 改消费 `FramePacket` + `DetectorTask` + `InferResult`；移除 `_raw=True` 与旧 `AIInference` 胖协议 | 端到端全链路回归（含 `scripts/check_package.py` 与主循环集成测试） |
