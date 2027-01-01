"""Every class that may cross a communicator edge, registered by stable tag.

Importing this module is what makes ``mstar.communication.wire`` able to
encode. It is kept apart from ``wire.py`` so the codec has no dependency on
the message definitions (and so the import cycle runs one way).

A tag is part of the wire format: rename a class freely, but changing its tag
breaks compatibility with a peer running the old build.
"""
from mstar.api_server.request_types import (
    APIServerMessage,
    ConductorStatus,
    DataWorkerProfile,
    LoraAdapterResult,
    PreprocessInput,
    PromptPart,
    RequestComplete,
    RequestFailed,
    ResultChunk,
    ResultTensors,
    ResultTokens,
    WorkersReady,
)
from mstar.communication.wire import _set_polymorphic, register
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.resources.base import CachedLease, CachedSnapshot, PublishedInfo
from mstar.engine.resources.kv.config import KVReqConfig
from mstar.engine.resources.kv.manager import PublishedKVInfo
from mstar.engine.resources.kv.rolling.config import RollingKVReqConfig
from mstar.engine.resources.kv.stream import Lease
from mstar.engine.resources.kv.transfer import (
    CudaIpcKVTransferInfo,
    KVTransferInfo,
    MooncakeKVTransferInfo,
    ShmKVTransferInfo,
)
from mstar.engine.resources.lora.config import LoraReqConfig
from mstar.engine.resources.position.manager import PublishedPositionInfo
from mstar.engine.resources.sampler.config import SamplingReqConfig
from mstar.engine.resources.sized.config import SizedValueReqConfig
from mstar.engine.resources.spec import ResourceReqConfig
from mstar.utils.ipc_format import (
    AbortRequest,
    ClientStreamRoute,
    ConductorMessage,
    DrainRequest,
    EdgeItems,
    EnableMetrics,
    FailRequests,
    InputSignals,
    LoadLoraAdapter,
    LoraAdapterAck,
    MessageBody,
    NewRequest,
    NewRequestConductor,
    ReadsDone,
    RemoveRequest,
    ScheduleTPNode,
    SetupDone,
    StopLoops,
    TensorReceived,
    TPNoSpeculation,
    UnloadLoraAdapter,
    UnpersistTensors,
    WorkerGraphsDone,
    WorkerMessage,
    WorkerStatus,
)

# The abstract field types; a value of one of these carries [tag, body].
_set_polymorphic(MessageBody, PublishedInfo, CachedLease, ResourceReqConfig, KVTransferInfo)

_TYPES: dict[str, type] = {
    # top-level envelopes
    "worker_msg": WorkerMessage,
    "conductor_msg": ConductorMessage,
    "api_msg": APIServerMessage,
    # worker-bound bodies
    "new_request": NewRequest,
    "remove_request": RemoveRequest,
    "drain_request": DrainRequest,
    "input_signals": InputSignals,
    "edge_items": EdgeItems,
    "tensor_received": TensorReceived,
    "unpersist_tensors": UnpersistTensors,
    "stop_loops": StopLoops,
    "schedule_tp_node": ScheduleTPNode,
    "tp_no_speculation": TPNoSpeculation,
    "client_stream_route": ClientStreamRoute,
    # conductor-bound bodies
    "wgs_done": WorkerGraphsDone,
    "setup_done": SetupDone,
    "abort_request": AbortRequest,
    "new_request_conductor": NewRequestConductor,
    "reads_done": ReadsDone,
    "fail_requests": FailRequests,
    "worker_status": WorkerStatus,
    "enable_metrics": EnableMetrics,
    # runtime LoRA adapters: api server -> conductor -> workers, and the acks back
    "load_lora_adapter": LoadLoraAdapter,
    "unload_lora_adapter": UnloadLoraAdapter,
    "lora_adapter_ack": LoraAdapterAck,
    # api-server bodies
    "result_tensors": ResultTensors,
    "result_tokens": ResultTokens,
    "request_complete": RequestComplete,
    "request_failed": RequestFailed,
    "conductor_status": ConductorStatus,
    "lora_adapter_result": LoraAdapterResult,
    "workers_ready": WorkersReady,
    "result_chunk": ResultChunk,
    "preprocess_input": PreprocessInput,
    "data_worker_profile": DataWorkerProfile,
    "prompt_part": PromptPart,
    # polymorphic leaves
    "fwd_pass_info": CurrentForwardPassInfo,
    "published_kv": PublishedKVInfo,
    "kv_lease": Lease,
    "snapshot_lease": CachedSnapshot,
    "cuda_ipc_kv_transfer": CudaIpcKVTransferInfo,
    "shm_kv_transfer": ShmKVTransferInfo,
    "mooncake_kv_transfer": MooncakeKVTransferInfo,
    "published_position": PublishedPositionInfo,
    "kv_req_config": KVReqConfig,
    "sampling_req_config": SamplingReqConfig,
    "lora_req_config": LoraReqConfig,
    "rolling_kv_req_config": RollingKVReqConfig,
    "sized_value_req_config": SizedValueReqConfig,
}

for _tag, _cls in _TYPES.items():
    register(_tag, _cls)
