# Box MCF 周期边界与缓存重构执行计划

交接给 DeepSeek。仓库根目录为 `/mnt/xiaodong/xiaoliang/software/LSS_python`，下文源码路径均相对该目录。调研基线为 `122de52`。这是临时规划，尚未实施。执行前查看工作区现状，保留用户已有修改。

## 1. 已确认的目标与边界

- 覆盖 `bin/cal_MCF_box`、`bin/cal_MCF_box_mpi`、`bin/cal_MCF_box_ap`、`bin/cal_MCF_box_ap_mpi`。串行与 MPI 统一通过 `src/LSS_python/corrfunc.py::call_DDsmu` 调用 Corrfunc.theory.DDsmu。
- 新增 `--periodic`，默认关闭，只控制 DD、DR、RR 的配对边界。mark 始终采用周期定义。保留实际 Random catalog、Landy–Szalay 估计量、原有归一化和零距离自配对处理。无 Random 的解析估计量留给独立脚本，本次不实现。
- Box MPI 全盒测量要求每轴非周期至少 2 块，周期至少 3 块。单个数扩展到三轴，三个数逐轴检查。`--ngrids 1 4 4` 一律拒绝，`2 4 4` 仅允许非周期。MPI rank 数量独立，保留单 rank 运行。
- 取消所有默认结果及缓存路径。新 pair 文件继续由 joblib 保存 NumPy structured array，使用 `dtype.metadata`。权重模式优先读取元数据，缺失时回退至旧逻辑。
- 保持 Mock、Jackknife、Subsample、协方差缓存及外部 Corrfunc 源码不变。共享函数增加可选关键字参数并保留旧默认值，Box 专属限制只在相应工作流生效。

## 2. 建议执行顺序

### A. 统一配对入口

1. 在 `src/LSS_python/corrfunc.py::call_DDsmu` 增加关键字 `periodic=False`，统一构造 auto/cross、有无 pair_product 权重的参数。保留线程、refine factors、verbose 和原始结果字段。非周期允许没有盒长，周期必须提供有限正的全盒长度。
2. 在 `src/LSS_python/tpcf.py::run_tpCF` 末尾增加关键字 `periodic=False, boxsize=None`，移除六处直接调用，改用上述封装。保留 run_parts、output_dict、精度和返回字典约定。RR-only 不访问 Data。不要改动 run_tpCF_mock。
3. 统一标量或三轴盒长的规范化。周期测量要求 smax 严格小于最短盒边的一半。仅对周期配对用的 XYZ 按各轴取模到 [0,L)，不改权重列，不原地污染调用者或非周期配对坐标。确保回写到目录表精度后上边界仍合法。

### B. MPI 分块与任务覆盖

- `src/LSS_python/pair_counting.py` 串通 split_catalog_into_blocks、build_pair_tasks、count_pair_task、count_pairs、count_pairs_in_blocks。实际全盒邻居生成点是 build_pair_tasks，不能只改另供协方差使用的 get_neighbors。
- 所有分块测量保持 smax ≤ min(L_i/N_i)。周期每轴邻居为 ((c-1)%n, c, (c+1)%n)，三轴做笛卡尔积，覆盖面、棱、角和自身。依赖每轴 ≥3 的实现应在周期任务生成前校验该前提。非周期继续截断邻居，保留现有上边界落末块规则。
- 跳过空块。DD/RR 只调度 first ≤ second，同块 auto 倍数 1，跨块 cross 倍数 2。DR 保留两个块方向，始终 cross，倍数 1。保留全局坐标，每次调用传全盒有效三轴长度，禁止传块宽或额外复制镜像粒子。
- `src/LSS_python/tpcf_mpi.py` 从 run_tpCF_mpi 经 _prepare_work、_build_block_packages 到 _count_local_tasks 传递周期标志和有效盒长。保持现有任务分配、归并、root 异常通知及可选结果广播。公共 Mock 路径保留原行为。
- `src/LSS_python/tpcf_mpi_cli.py` 在 Box 分支传递参数。root 负责读写与复用决定，其他 rank 接收一致的执行计划。校验失败、跳过、全部命中缓存均不得导致部分 rank 等待。

### C. CLI、AP 与 mark

| 入口 | 盒长与分块 | 工作内容 |
|---|---|---|
| cal_MCF_box | 周期时必须指定 --boxsize，接受一个或三个值 | 统一显式路径、完整测量和 RR-only，删除默认路径拼接及探测 |
| cal_MCF_box_mpi | 始终要求 --boxsize、--ngrids | 更新校验、帮助与配置输出 |
| cal_MCF_box_ap | 保留原始标量 --boxsize | 保留薄入口，修改 tpcf_ap_cli.py 中的共享解析、准备和串行调用 |
| cal_MCF_box_ap_mpi | 原始 --boxsize 和 --ngrids 必填 | 使用 AP 后三轴盒长检查分块，传给 MPI |

- 四个入口无参数打印帮助并正常退出，保留已有参数别名。仅普通 Box 两个入口保留 RR-only。配置日志区分配对周期、mark 周期、原始及有效盒长。
- `src/LSS_python/tpcf_ap_cli.py::prepare_ap_catalogs` 使用 `AP.py::snap_box_convert_main` 的 boxsize_new。Data、Random 做同一 AP 变换。串行 main 不再丢弃第三个返回值。周期半盒与分块检查用变换后长度。缓存命中前也要能确定 AP 几何，可复用现有变换因子，避免为判断是否跳过而重算 mark。
- 普通 Box 由 `measurement_weights.py` 读取上游周期 mark，不重新估计，也不声称已验证输入的生成边界。AP 加权始终用变换后的周期盒重算 n、gn 或固定半径密度。给 mark 单独使用规范化坐标，避免 `marks.py::create_rho` 因坐标等于盒长而扩大盒子。非周期配对仍使用原 AP 坐标。固定半径继续要求 r < min(L_i)/2。保持梯度归一化、幂次只应用一次和 Random 自身权重语义。

### D. 显式文件管理和缓存复用

建议新增 `src/LSS_python/tpcf_cache.py`，集中管理 Box 的路径、复用判定、元数据和 joblib 读写。兼顾库函数直接传 output_dict 的写入路径，避免 CLI 和底层重复写同一文件。

| 参数 | 规则 |
|---|---|
| --tpcf_filename | 完整测量必填，RR-only 不需要 |
| --rr_filename | 完整测量与 RR-only 均必填 |
| --dd_filename、--dr_filename | 分别可选，未给时对应项仅在内存计算，不探测磁盘 |
| --save_dd_dr | 要求同时显式给出 DD、DR 路径，仅保存新计算项 |
| -force / -f | 重算 tpCF、DD、DR。未启用保存时不覆盖旧 DD、DR |
| --force_rr | RR-only 或进入完整计数时强制重算并写 RR。已有有效 tpCF 的跳过规则保持原语义，完整重算两者需同时给两个强制参数 |

- 不再隐式查找或生成 DD_temp.pkl、DR_temp.pkl、RR_temp.pkl、tpCF_temp.pkl，不删除历史文件。已显式给出的 DD/DR 文件可在未启用保存时复用。
- 对已有 tpCF 和 RR-only 的提前跳过也执行兼容性检查。只检查本次真正需要复用的文件。强制重算时绕过对应旧文件的复用检查。冲突时报告路径、字段、缓存值、请求值及相应重算参数，不静默覆盖。
- 串行与 MPI 均在最终写入之前附加元数据。MPI 的 _array_layout 使用 dtype.descr 重建 dtype 会丢失 metadata，启用 broadcast_result 时单独传回元数据并恢复，检查 root 与其他 rank 的返回结果一致。

## 3. 存储与兼容性契约

### Pair 文件

保持 joblib.load(path) 直接返回 ndarray，保留字段 smin、smax、savg、mu_max、npairs、weightavg 及其类型、顺序和形状。保留旧 mumax 字段读取兼容。禁止外包 counts 字典或依赖额外 JSON 文件。建议采用以下命名空间和字段，序列化用简单 Python 类型。

```python
metadata = {
    "format_version": 1,
    "pair_type": "RR",
    "geometry": {"periodic": True, "boxsize": (1000., 1000., 1000.)},
    "binning": {"sedges": tuple(sedges), "mubin": int(mubin)},
    "weights": {"with_weight": True, "weight_type": "pair_product"},
    "ap": None,
}
tagged = result.view(np.dtype(result.dtype, metadata={"LSS_python": metadata}))
info = (tagged.dtype.metadata or {}).get("LSS_python")
```

示例省略输入身份和具体权重参数。实现时保留已有无关 dtype 元数据。显式比较元数据，不能依赖 dtype 相等判断。分箱校验兼顾非等距 sedges、μ 边界、形状与底层浮点精度。

- DD 校验 Data、有效 Data mark 和几何。DR 同时校验 Data、Random 及各自有效权重。RR 仅校验 Random、其有效权重及几何，不引入 Data 文件、mark 方法、幂次等无关依赖。不同 Data mark 在 Random 和计算配置一致时可以共用 RR。
- 对三类文件均校验 pair 类型、分箱、配对边界、周期有效盒长及相关 AP 信息。AP 记录 fiducial、modify、redshift、原始及变换后盒长。MPI rank 数、线程数、合法 ngrids 不作为复用障碍。输入身份建议用规范绝对路径、文件大小及 mtime_ns，并记录影响计数的有效精度。库调用缺少来源时如实标识，不伪造身份。
- 权重读取按单个 histogram 处理。新缓存优先使用 weights.with_weight，包括显式 False。仅缺失标志时回退旧 np.any(weightavg != 0) 判断。新计算项使用实际计数模式。核对 `tpcf.py::cal_tpCF_from_pairs`、extract_npairs 及 CLI 传入的 dd_weighted、dr_weighted、rr_weighted。保留显式调用参数及旧重采样语义。加权且全零的 weightavg 必须得到零加权和。
- 历史无元数据缓存建议仅在非周期模式下核对可验证字段并警告后复用。周期模式拒绝缺少周期依据的旧缓存和旧 tpCF 跳过。已知不兼容、元数据损坏或未知版本不得当作旧缓存静默通过。

### 最终 tpCF

保持 joblib 字典和已有物理量、权重字段。新增 measurement_metadata，包含版本、配对周期、mark 周期约定、有效盒长、AP、估计量及判断跳过所需的输入和配置。兼容 `src/LSS_python/xismu.py::_read_from_BINARY` 按键读取。不要改写协方差 RR 的独立字典格式。

## 4. 验收与交付

优先使用已有测试或小规模内存验证。遵守仓库 AGENTS.md，英文代码注释，不新增测试文件或框架，不运行全量回归。耗时或复杂的验证先确认。以下为验收目标，尚未执行。

1. 先对照旧非周期结果，再比较周期整盒与分块。用跨面、棱、角的已知小样本独立核对最小镜像和周期平移不变性。覆盖非立方盒、空块、3×3×3 及至少一个轴大于 3 的网格。三块时检查首尾回绕。该轴任意两块均为周期邻居，另用四块及以上检查不相邻块未被错误调度。
2. 分别核对 DD/DR/RR 的 npairs 精确一致、加权和与 tpCF 在合理浮点容差内一致。包含 smin=0 自配对、全零加权、单位权重及非单位 Random。验证 AP 恒等与各向异性变换，切换 periodic 后 AP mark 不变。
3. 检查无参数帮助、非法网格、缺失必填路径、RR-only 不读 Data、无隐式缓存、强制重算和缓存冲突。确认同一 Random 在不同 Data mark 间可复用 RR，反向切换周期也会拒绝不匹配缓存。
4. 核对 joblib 读回、原字段访问、metadata 及旧权重回退、MPI root 写入和可选广播。已有 `tests/test_cal_2pcf_box_mpi.py` 的 _base_args、默认文件预期和 _compare_xi 严格键集合需对照新契约，保持数值断言。参考 `tests/test_measurement_weights.py`、`tests/test_pair_counting.py`、`tests/test_tpcf_mpi.py`、`tests/validate_tpcf_mpi.py`。旧示例 BOX_SIZE=20、smax=8 适合非周期两块，周期三块需调整尺度。
5. 更新 `doc/tpcf_mpi.md` 及涉及的 CLI 文档。交付报告列明改动、依赖、调用方式、验证结果、未验证项，以及实际输入、中间文件、缓存、日志、临时文件、检查点和最终输出的绝对路径、用途、格式、生成与清理状态。不得触碰用户生产缓存。

调研环境曾验证 NumPy 2.2.6、joblib 1.5.3 的内存往返能保留 dtype.metadata，Corrfunc 2.5.3 支持三轴周期盒。该结论仅用于设计依据，不能替代改造后的端到端验收。MPI 依赖 mpi4py 和启动器，AP mark 依赖现有 SciPy、Numba、freud 等环境。执行中遇到无法从仓库确认的关键事实先询问用户。
