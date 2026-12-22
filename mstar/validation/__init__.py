"""One pass over a deployment, which the conductor runs before it spawns a worker.

``validate_deployment`` runs every startup check that needs only the model,
the serving YAML and the environment, and reports every problem it finds at
once. The checks left on the worker need what only the worker builds: its
communicator, its built resources and capture results, and live process
groups across ranks.
"""

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from mstar.distributed.base import ShardingConfig
from mstar.engine.precision import deployment_precisions
from mstar.engine.resources.lora.serving import refuse_unresolved_lora_adapters
from mstar.engine.resources.sequence_shard import SeqShardSpec
from mstar.engine.state.adapters import paged_pools, spec_overrides, state_setup
from mstar.engine.state.analysis import deployment_problems, split_read_problems, state_declaration_problems
from mstar.model.base import (
    Model,
    WorkerGraph,
    built_resources,
    enabled_resources,
    node_moe_parallel_configs,
)
from mstar.model.multimodal import SUPPORTED_MODALITIES
from mstar.validation.client_streams import check_client_streams
from mstar.validation.knobs import check_knobs
from mstar.validation.placement import check_worker_graphs, node_groups_problems, routing_weights_problems
from mstar.validation.resources import check_resources, kv_format_problems, resources_shape_problem


class DeploymentError(ValueError):
    """Every problem ``validate_deployment`` found, one per line."""

    def __init__(self, config_path: str, problems: list[str]):
        self.config_path = config_path
        self.problems = problems
        count = f"{len(problems)} problem{'' if len(problems) == 1 else 's'}"
        listed = "\n".join(f"  - {problem}" for problem in problems)
        super().__init__(f"{config_path}: {count}; no worker was started:\n{listed}")


# What a model's YAML reader raises on a value of the wrong shape (a list
# where it reads a mapping, say): reported with the rest, not raised past them.
_UNREADABLE = (TypeError, AttributeError, KeyError, IndexError)


def positive_int(name: str, value: Any) -> int:
    """``value``, a deployment's ``name``; ValueError unless a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _unreadable(step: str, e: Exception) -> str:
    return f"{step} could not read the config: {type(e).__name__}: {e}"


def _checked(step: str, check, *args) -> list[str]:
    """``check(*args)``'s problems; a model hook it calls may read checkpoint
    files (FLUX.2 klein's walk graphs), and that failure is one more problem."""
    try:
        return check(*args)
    except (ValueError, OSError) as e:
        return [f"{step} failed: {type(e).__name__}: {e}"]
    except _UNREADABLE as e:
        return [_unreadable(step, e)]


class Deployment(NamedTuple):
    worker_graphs: list[WorkerGraph]
    sharding_config: ShardingConfig


def _lora_root_problems(model: Model) -> list[str]:
    astray = sorted({root.node for root in model.lora_roots()} - set(model.nodes))
    if not astray:
        return []
    return [
        f"lora_roots() declares roots on {astray}, which are not nodes of the model: a pool there binds no node, "
        "so an adapter's modules on them would load and never apply"
    ]


def node_sp_sizes(worker_graphs: Iterable[WorkerGraph]) -> dict[str, int]:
    """Each node's SP size, the largest over the worker graphs that run it: a node can split in one walk's graph
    (its prefill) and not in another's (its decode)."""
    sizes: dict[str, int] = {}
    for graph in worker_graphs:
        for node in graph.section.get_nodes():
            sizes[node] = max(sizes.get(node, 1), graph.sp_size)
    return sizes


def validate_deployment(
    model: Model, config: Mapping[str, Any], config_path: str,
) -> Deployment:
    """Check the parsed YAML at ``config_path`` against ``model`` and return
    the worker graphs and sharding config to deploy.

    Raises ``DeploymentError`` listing every problem. The checks on worker
    graphs run only once ``node_groups`` places every walk, since the graphs
    cannot be built before that.
    """
    if not isinstance(config, Mapping):
        raise DeploymentError(config_path, [f"the config must be a YAML mapping; got {config!r}"])
    problems = list(check_knobs())
    if "max_seq_len" not in config:
        problems.append("the config must define `max_seq_len`")
    for key in ("colocate_workers", "mps"):
        if key in config and not isinstance(config[key], bool):
            problems.append(f"{key} must be true or false, got {config[key]!r}")
    if (
        "colocate_workers" in config
        and "mps" in config
        and isinstance(config["colocate_workers"], bool)
        and isinstance(config["mps"], bool)
        and config["colocate_workers"] != config["mps"]
    ):
        problems.append("colocate_workers and mps disagree; set only colocate_workers")
    unpausable = config.get("unpausable_outputs", [])
    if not isinstance(unpausable, list) or not all(
        isinstance(output, str) and output in SUPPORTED_MODALITIES for output in unpausable
    ):
        problems.append(
            f"unpausable_outputs must be a list of output modalities from {sorted(SUPPORTED_MODALITIES)}, "
            f"got {unpausable!r}"
        )
    if (workers := config.get("preprocess_workers")) is not None:
        try:
            positive_int("preprocess_workers", workers)
        except ValueError as e:
            problems.append(str(e))
    # model hooks read `resources:` as a mapping; check_resources reports a bad one
    resources_readable = resources_shape_problem(config) is None
    if resources_readable:
        try:
            model.validate_config_yaml(config, config_path)
        except ValueError as e:
            problems.append(str(e))
        except OSError as e:
            problems.append(f"validate_config_yaml failed: {type(e).__name__}: {e}")
        except _UNREADABLE as e:
            problems.append(_unreadable("validate_config_yaml", e))
        try:
            refuse_unresolved_lora_adapters(config)
        except ValueError as e:
            problems.append(str(e))
        except _UNREADABLE as e:
            problems.append(_unreadable("refuse_unresolved_lora_adapters", e))

    problems += routing_weights_problems(config)
    malformed = node_groups_problems(config)
    problems += malformed
    if not malformed:
        try:
            # every placed node's precision, the deployment's blocks over the model's;
            # read only once node_groups can be
            deployment_precisions(model, config)
        except (ValueError, TypeError) as e:
            problems.append(str(e))
    deployment = None
    if not malformed:
        # refuses the placement (check_placement) once the model has read it
        try:
            worker_graphs = model.get_worker_graphs(config_path)
            sharding_config = model.get_sharding_config(config_path)
        except DeploymentError as e:
            problems += e.problems
        except ValueError as e:
            problems.append(str(e))
        except OSError as e:
            problems.append(f"reading node_groups and sharding_config failed: {type(e).__name__}: {e}")
        except _UNREADABLE as e:
            problems.append(_unreadable("reading node_groups and sharding_config", e))
        else:
            deployment = Deployment(worker_graphs, sharding_config)
    # After get_worker_graphs: a model may declare resources by placement
    # (BAGEL's disaggregated prefill), and workers get the model as it is now.
    # a model may read checkpoint files here (LTX-2.5): its failure joins the
    # problems found so far, and only the checks that need the specs are skipped
    specs = None
    try:
        declaration_problems = state_declaration_problems(model)
        problems += declaration_problems
        if declaration_problems:
            problems.append("the `resources:` checks, which need the declarations, were skipped")
        else:
            # a malformed config still takes the model's kernel settings, which bind its eager reads
            setup, setup_problems = state_setup(
                config if not malformed and resources_readable else {}, model.declare_state(), model.kernel_settings(),
            )
            problems += setup_problems
            # a `resources:` block check_resources refuses turns no resource on
            specs = enabled_resources(model, config if resources_readable else {**config, "resources": None}, setup)
            if resources_readable:
                # each placed node's lockstep instance, as the engine sizes it (`Engine.load_model`)
                instance = {} if deployment is None else {
                    node: graph.instance_size
                    for graph in deployment.worker_graphs for node in graph.section.get_nodes()
                }
                problems += deployment_problems(model, config.get("resources") or {}, instance)
    except (ValueError, OSError) as e:
        problems.append(
            f"declaring the node resources failed: {type(e).__name__}: {e}; "
            "the `resources:` checks, which need the declarations, were skipped"
        )
    except _UNREADABLE as e:
        problems.append(_unreadable("declaring the node resources", e))
    checked_config = spec_overrides(config) if resources_readable else config
    if specs is not None:
        problems += _checked("checking the node resources", check_resources, model, specs, checked_config)
        if resources_readable and deployment is not None:
            # from the finished specs (overrides and `derive` applied), as the engine passes them
            sp_sizes = node_sp_sizes(deployment.worker_graphs)
            sp_nodes = {node for node, sp in sp_sizes.items() if sp > 1}
            split = {
                node: spec.labels for spec in specs if isinstance(spec, SeqShardSpec) and spec.splits
                for node in spec.nodes & sp_nodes
            }
            sdpa_reads = [read for read, binding in setup.by_read.items() if not binding.plans]
            problems += _checked(
                "checking the split reads", split_read_problems, model.declare_state(), sdpa_reads, split,
            )
            problems += kv_format_problems(specs, paged_pools(model.declare_state()), sp_sizes)
        # the placement checks see what the workers build of them
        try:
            specs = built_resources(specs)
        except (ValueError, OSError) as e:
            problems.append(f"building the node resources failed: {type(e).__name__}: {e}")
            # the placement checks still see the specs built whole; a per-node one (LoRA) may be what
            # failed, and reading it again would raise again
            specs = [spec for spec in specs if not spec.per_node]
    # after get_worker_graphs too: a model may shape its walks from the deployment (BAGEL)
    problems += _checked("checking the LoRA roots", _lora_root_problems, model)
    problems += _checked(
        "checking the client streams", check_client_streams,
        model, config, deployment.sharding_config if deployment is not None else None,
    )
    if deployment is not None:
        # get_sharding_config parsed these already, so this can't raise here
        moe_parallel = node_moe_parallel_configs(config["node_groups"])
        problems += _checked(
            "checking the worker graphs", check_worker_graphs,
            model, deployment.worker_graphs, deployment.sharding_config, specs, moe_parallel,
        )

    if problems:
        raise DeploymentError(config_path, problems)
    return deployment
