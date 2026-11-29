# 源码级复核：可训练集合、门项、首答案查询、cache

日期：2026-11-28。这一份是 `CLAUDE.md`「建议先做的研究」里第一组的执行结果：
**只读源码和已保存的 checkpoint，不训练、不加载模型**。

工具：`research/tools/checkpoint_audit.py`（直接读 safetensors，不加载 torch 模型）。

## 结论先说

**仓库里所有用于本文分析的臂，`gate_multiplier` 都是 0.0，传输项是一个可证明的恒等 no-op。**
这不是 bug，是**有意的、文档写明的**设计：这些臂测的是"把 LoRA 放在哪些层"，
**不是**测传输机制本身。交接文档的「当前 CoTA 为 … 音频—文本 attention 聚合差条件门」
描述的是**代码里存在的能力**，**不是这些臂实际训练过的东西**。

**这一条必须写进论文的实验设置**：如果论文说"CoTA-LoRA 的层段效应"，
读者会以为测的是 CoTA 的传输机制；**实际测的是一个不带传输项的低秩更新**。
不写清楚这一点，审稿人会认为结果被误述。

## 1. 可训练集合

`experiments/ms_swift_librispeech/plugin.py` 的 `_params` 决定哪些参数进优化器。
以 `A-last4-s43` 为例（`initialization.json` 记录）：

```
trainable_parameters: 131104
trainable_names:      每层 3 个 —— down (A), up (B), gate (g)
                      thinker.model.layers.{32,33,34,35}.self_attn.ta_adapter.{down,up,gate}
```

- **R / g / C / A / B 的对应**：
  - `down` = A（rank × in_features，Kaiming 初始化）
  - `up` = B（out_features × rank，**零初始化**）
  - `gate` = g（rank，**零初始化**）
  - **独立 C（`transport_up`）不存在**：所有臂的 `independent_transport_up` 都是假
  - **上下文门（`gate_weight`）不存在**：`transport_gate` 是 `None`
- **参数计数自洽**：4 层 × (8×2048 + 2048×8 + 8) = 4 × 32,776 = **131,104** ✓
- **多层臂**（A-all 等，36 层）：36 × 32,776 = **1,179,936** ✓
  与 `experiments/hearside_pilot/README.md` 第 27 行写的数完全一致。

**所以本文分析里的"CoTA"实际是**：`up @ down @ ordinary` 的一个 r=8 低秩更新，
加一个**没有梯度的**门项。

## 2. 门项为什么不动 —— 数值验证

源码路径：

- `swift_asr_ta_runtime.py:470` —
  `unused = self.ta_adapter.gate_multiplier == 0. and self.ta_adapter.transport_up is None`
  → `contrast = None if unused else _transport(...)`
- `swift_asr_ta_runtime.py:59-64` — `contrast is None` 时走**不含 `gate` 的**早退分支：
  `return self.scale * F.linear(F.linear(ordinary.float(), self.down), self.up)`

**门项只通过 `gate * extra` 进入计算图**，而 `extra` 就是被跳过的那一项。
所以 `gate_multiplier == 0` 时，**前向图里根本没有 `gate` 这个节点**，
`dL/dgate` 是**不存在**，不是"零"。

数值验证（复刻 format 4 的前向，`down`/`up` 取非零值以保证 loss 非零）：

| `gate_multiplier` | loss | `grad(gate)` | `|grad(up)|` | `|grad(down)|` |
|---|---:|---|---:|---:|
| 0.0 | 264.6608 | **None（不在计算图里）** | 1067.006 | 105.081 |
| 1.0 | 264.6608 | 77.271 | 1067.006 | 105.081 |

并且：`gate_multiplier=0` 且 `gate=0.7`（非零）时，
`forward(contrast=None)` 与 `forward(contrast=v)` 的最大差 **0.000e+00**（逐位相同）。

**结论**：`gate_multiplier=0` 让传输项**逐位**成为恒等 no-op。
这与仓库 README 第 35 行的记载一致（"gate 参数此时没有梯度（原先是零梯度）"），
也对应单元测试 `test_zero_multiplier_skips_the_contrast_without_changing_outputs_or_gradients`。

### 2b. **来自训练本身的独立证据**（比读源码更强）

每个 checkpoint 里都存了 `optimizer.pt`，那是**训练循环自己写的**。
Adam **只会为它真正更新过的参数分配状态**（`exp_avg`、`exp_avg_sq`）。
所以：**门项有没有优化器状态，直接回答"训练时它有没有拿到过梯度"**，
而且这个证据**完全不依赖对前向代码的解读**。

工具：`research/tools/gate_optimizer_state.py`。以 `A-last4-s43`（264 步）为例：

```
index parameter                                                      optimizer state?
    0 thinker.model.layers.32.self_attn.ta_adapter.down                           yes
    1 thinker.model.layers.32.self_attn.ta_adapter.up                             yes
    2 thinker.model.layers.32.self_attn.ta_adapter.gate                          NONE
    3 thinker.model.layers.33.self_attn.ta_adapter.down                           yes
    4 thinker.model.layers.33.self_attn.ta_adapter.up                             yes
    5 thinker.model.layers.33.self_attn.ta_adapter.gate                          NONE
    6 thinker.model.layers.34.self_attn.ta_adapter.down                           yes
    7 thinker.model.layers.34.self_attn.ta_adapter.up                             yes
    8 thinker.model.layers.34.self_attn.ta_adapter.gate                          NONE
    9 thinker.model.layers.35.self_attn.ta_adapter.down                           yes
   10 thinker.model.layers.35.self_attn.ta_adapter.up                             yes
   11 thinker.model.layers.35.self_attn.ta_adapter.gate                          NONE
```

**全部 44 个臂、全部 144 个门参数：0 个有优化器状态；
而 100% 的 `down`/`up` 因子都有**（多步之后仍非零）。

**所以门项在每一个臂里都从未被更新过。** 这不是"学得小"，是"没有被步进过"。

**checkpoint 张量侧的旁证**：所有臂保存的 `gate` 张量**全为 0**
（`nonzero 0/8`，`min = max = mean = +0.000000`）——
如果门项真的参与了训练，它不会一个比特都没动。

## 2c. **历史臂连独立 C 都没有**（审计确认，44 个臂全部）

`checkpoint_audit.py` 对全部历史臂的结果：

```
   --- AQ-all
       gate_multiplier      0.0
       transport_gate       None
       independent_C        None
       saved factors        down x36, gate x36, up x36
```

**历史臂保存的因子只有 `down`、`up`、`gate` 三个。**
没有独立的 `transport_up`（C），没有 `gate_weight`。

这一点很重要，因为它把"传输机制缺席"的证据从一条变成两条**互相独立**的：

1. **共享门项**：`gate_multiplier = 0.0` ⇒ 门项乘子为零 ⇒ 传输对比项不进前向。
2. **独立 C 项**：C 因子根本不存在 ⇒ 即使门项打开，也没有第二条传输通路。

在 `_SharedAtoms._project` 里，传输分支是

```python
def _project(self, coeff, extra):
    update = F.linear(coeff, self.up)
    if self.transport_up is not None:
        update = update + F.linear(extra, self.transport_up)
    return update
```

**C 这一条通路根本不过门项。**
所以历史臂是**双重缺席**：共享门项被乘子关掉，独立 C 项压根没建。

**因此历史臂在数学上与"普通 r=8 LoRA"完全等价。**
CLAUDE.md 说"完整关闭传输需关闭共享门项和独立 C 项"——历史臂**两项都关了**。
这不是"部分关闭"，是**完整关闭**。

### 2d. **传输项真的有效吗？**（在数值上真正生效的配置下实测）

新的三臂比较（§7）要跑 `cota-qa-live`：multiplier 1 + FP32 传输通路 + 16× 门学习率。
在 16 行的小冒烟训练上实测：

- **36/36 个门参数拿到了优化器状态**（对比：历史臂 0/144）；
- 门权重**从全零变成了非零**（8 步后 max |gate| ≈ 1.2e-3）；
- `transport_up`（C）**从零初始化长到 |.| ≈ 15**（普通 `up` 是 0.026 量级）。

**但有一个必须记下来的警告：**
在同一个冒烟跑里，**被选中评测的 checkpoint-1 的门项仍然是全零**
（开发集分数打平，`select()` 取**第一个**最大值）。
所以"门项可训练"不等于"被评测的那个 checkpoint 的门项是活的"。

**为此在比较脚本里加了显式检查**（`run_comparison.sh` 的 gate-live 段）：
读**被选中 checkpoint** 的 `gate` 张量，若仍为数值零就**打印 WARNING**，
并且这条 WARNING 本身就是结果——那意味着这个臂测的还是和历史臂一样的东西。

**另一个更根本的观察：** `gate` 的 |.| ≈ 1e-3，而独立 C 的 |.| ≈ 15。
按 `_project` 的结构，**C 这一条通路上没有门项**，
所以真正起作用的是 C，不是门。
**门项是被乘在 `A·contrast` 上的那一项**（`coeff + gate * extra`），
它的量级比 C 小几个数量级。
**所以"传输机制"真正起作用的是独立 C，而不是条件门。**
这一点必须在论文里说清楚，否则会把功劳记错地方。

## 3. 首答案查询

`_answer_query`（`swift_asr_ta_runtime.py:286-311`）在 `transport_gate` 不为 `None` 时才被调用
（`layout()` 第 572-576 行：`mode is None` 就直接返回普通 layout）。
**所有臂的 `transport_gate` 都是 `None`**，所以**首答案查询机制在这些臂里根本没有启用**。

代码本身的正确性（供将来启用时参考）：
- `positions = first_label - 1`，即第一个被监督 token 的**前一个**位置；
- 有硬校验：`(first_label > 0)` 且该位置的 label 必须等于 `input_ids` 的对应值，
  否则 `raise ValueError('Each training row needs a visible prompt and a supervised next token')`；
- 还有 `not (valid & ~audio).gather(...)` 的校验，保证该位置是**有效文本 token**；
- `labels` 必须是**完整未移位**的（`labels.shape != input_ids.shape` 直接报错）。

**监督的形状**（`initialization.json` 的 `supervision` 字段）：
`sequence_tokens: 312`、`audio_placeholders: 248`、`supervised_tokens: 3`、`decoded_target: "B"`。
**每条训练样本只监督 3 个 token**——这是"短答案封闭式多选"任务，
也解释了为什么 4,916 行 IEMOCAP 只训 264 步。

## 4. 模态 mask

`_layout`（第 512-528 行）建立 `audio = input_ids.eq(audio_token_id) & valid` 和 `valid`。
**它要求**：
- `input_ids` 是**展开后**的 `[batch, sequence]`（打包/无填充被拒绝）；
- `attention_mask` 必须是与 `input_ids` 同形状的 **2-D 二值**掩码；
- 拒绝 packing、拒绝外部传入的 KV cache、拒绝视觉输入。

**传输项的模态划分**（`_transport`，第 385-419 行）：
`visible` = `valid` 且位置 ≤ 当前 query 位置；`audio` 与 `~audio` 分别求条件概率，
差值乘到 value 上。**没有独立的"模态 mask"超参**——划分完全由 audio token id 决定。
所以「模态 mask」在当前实现里**不是可调项**，是**构造性的**。

## 5. cache

- 只支持 `DynamicCache`（`type(past_key_value) is not DynamicCache` 直接报错）；
- `generate` 被包装成**保留原始 prompt layout**（`frames.set(frames.get() + (layout(prompt, kwargs),))`），
  注释写明"GenerationMixin 反复调用 Thinker.__call__（而且不走 outer.forward）"；
- 生成出来的文本槽位在 `_transport` 里被显式补齐：
  `F.pad(audio, (0, k - audio.size(1)), value=False)` / `F.pad(valid, ..., value=True)`，
  注释是"prompt 之外的槽位是生成的文本；把补齐的 prompt key 单独掩掉"。
- **梯度检查点被显式拒绝**（Omni 路径）：`swift_asr_ta_runtime.py:581-582`
  "disable gradient checkpointing: recomputation would run outside the TA layout scope"。
  Qwen3-ASR 路径则用 non-reentrant replay 单独处理。
  **这与交接文档「当前动态版拒绝 Omni 梯度检查点」一致，且已在本仓库核实。**

## 6. 这一组复核对论文的影响

1. **必须写清楚**：本文分析测的是**不带传输项的低秩更新**的层段效应，
   不是 CoTA 传输机制的层段效应。
2. **「CoTA-LoRA」这个名称在本文的实验表里要加限定**，
   否则就是**误述方法**——审稿人按名称理解会去查传输项。
3. **传输机制本身在本文里没有被测过**。仓库里 `experiments/cota_review/configs/`
   有一批 `gate_multiplier: 1.0` 的配置（stage0-legacy / stage1-lr），
   **但那些不是本文分析用的臂**，也没有在本轮核对过的结果里。
   **如果论文要谈传输机制，必须另做实验并单独报告，不能拿本轮的层段结果去支持。**
4. **一个可以顺手做、零成本的事**：既然 `gate_multiplier=0` 与 `=1` 在数值上等价于
   「无传输项」vs「有传输项」，而**本文所有臂都是 0**，
   那么本文的**层段结论严格来说是"低秩更新的层段结论"**，
   这一点在措辞上必须精确。

## 7. 各因子**实际移动了多少**（本次新增，且是**验证过的**）

仓库只保存了初始化的 SHA256，**没有保存初始张量**。
但初始化是**完全可复现**的：`adapter_audit.initialize_pair` 用**独立的 CPU RNG**
（`torch.Generator().manual_seed(seed)`）逐层抽 `kaiming_uniform_(a=sqrt(5))`，
初始 B 恰好为零（PEFT 约定）。

**所以可以重建初始 A，然后用记录的 SHA 检验重建是否正确**——
这是**验证**，不是假设。工具：`research/tools/adapter_displacement.py`。

**对全部 30 个臂逐一验证：SHA 全部精确匹配**（`VERIFIED`），
所以下面的位移量是**真实位移**，不是估计。

| 臂 | 层数 | 相对 A 位移（均值） | 区间 | 乘积 \|BA\|（均值） |
|---|---:|---:|---|---:|
| A-first4 | 4 | **0.529** | [0.467, 0.571] | 1.061 |
| A-first4-s43 | 4 | 0.497 | [0.403, 0.607] | 1.027 |
| A-first4-s44 | 4 | 0.451 | [0.411, 0.488] | 0.891 |
| A-last4 | 4 | **0.442** | [0.361, 0.485] | 0.975 |
| A-last4-s43 | 4 | 0.446 | [0.384, 0.501] | 0.934 |
| A-last4-s44 | 4 | 0.300 | [0.272, 0.319] | 0.547 |
| A-mid4 | 4 | 0.387 | [0.355, 0.463] | 0.755 |
| A-mid4-s43 | 4 | 0.370 | [0.348, 0.406] | 0.763 |
| A-mid4-s44 | 4 | 0.312 | [0.272, 0.367] | 0.624 |
| A-all | 36 | **0.236** | [0.129, 0.346] | 0.478 |
| A-all-s43 | 36 | 0.231 | [0.118, 0.337] | 0.484 |
| A-all-s44 | 36 | 0.206 | [0.105, 0.310] | 0.405 |
| AQ-all | 36 | 0.205 | [0.136, 0.331] | 0.367 |
| AQ-all-s43 | 36 | 0.255 | [0.146, 0.378] | 0.474 |
| AQ-all-s44 | 36 | 0.179 | [0.096, 0.271] | 0.320 |
| AQ-first4 | 4 | **0.718** | [0.658, 0.800] | 1.307 |
| B-audio | 36 | 0.325 | [0.000, 0.584] | 0.712 |
| C-post-audio | 36 | 0.219 | [0.133, 0.306] | 0.454 |
| D-all-shuffled | 36 | 0.232 | [0.114, 0.362] | 0.467 |

### 这条结果怎么用

**1. 层段效应有一个此前没有量化的混杂解释。**
4 层臂的 A 相对位移是 36 层臂的 **2–3 倍**（0.30–0.72 对 0.18–0.33），
乘积范数也是 **2–3 倍**。**层段臂不只是"参数少"，它们移动得更远。**
这是**参数量不同**的必然后果（同样的梯度、同样多的步数，更少的参数移动更多），
**但它意味着「后 4 层」和「多层」不只是容量不同，优化的难度也不同。**
论文必须写清楚：层段对照里**同时变了参数量和位移量**。

**2. 但它不能解释层段效应的方向。**
更大的位移通常意味着**更强的拟合**。而实测是：**位移最大的 `A-first4`（0.53–0.72），
在 IEMOCAP 上校正后比基座低 −5 到 −6 pp**；**位移最小的多层臂（0.18–0.24）
保留了 −5 到 −6 pp 的优势之外的判别能力**（第 4 章）。
**所以「移动得更远 = 学到更多」在这里不成立**——这条混杂**不足以**解释层段差异，
反而让「后 4 层移动得更远却更差」更值得解释。

**3. 乘积位移等于乘积本身**（`\|BA_trained − BA_init\| = \|BA_trained\|`，因为 `BA_init = 0`），
这一点是平凡的（初始 B 是零）。**真正可解释的量是乘积的最终范数**，
上面表里已经给了。

**4. `B-audio` 的区间下界是 0.000**——这个臂的更新只加在音频 token 位置上，
所以**大部分层在大部分训练样本上根本没被更新**，相对位移是 0。
**这是设计使然**（`update_positions='audio'`），不是缺陷。

**5. 一个必须写清的限制**：上面是**位移的量**，**不是位移的方向**。
方向要靠第 4 章的类别边缘分析和第 5 章的负翻转分析来读，
本节**不能**单独用来支持任何机制主张。

## 8. 一件**已设计但从未训练**的对照（影响论文能声称什么）

`experiments/cota_review/matrix.json` 里有 8 个臂的配置，
**但 `experiments/cota_review/` 下只有 `configs/` 和 `matrix.json`，没有任何 `result.json`**，
服务器上也没有对应的 `train/` 目录。**这些臂一个都没有训练过。**

| 臂 | 方法 | r/alpha | gate 乘子 | transport_gate | 独立 C | 可训练参数 |
|---|---|---|---:|---|---|---:|
| `cota-qa` | ta-lora | 8/16 | **1.0** | question_audio | 是 | 1,772,064 |
| `cota-qa-live` | ta-lora | 8/16 | **1.0** | question_audio | 是 | 1,772,064 |
| `cota-static` | ta-lora | 8/16 | **1.0** | static | 是 | 1,769,760 |
| `ctrl-audio-mean` | ta-lora | 8/16 | **1.0** | static | 是 | 1,769,760 |
| `ctrl-ordinary` | ta-lora | 8/16 | **1.0** | static | 是 | 1,769,760 |
| `lora-r12` | **lora** | **12/24** | — | — | — | 1,769,472 |
| `lora-r8` | **lora** | 8/16 | — | — | — | 1,179,648 |
| `shared-r12` | ta-lora | 12/24 | **1.0** | static | 否 | 1,769,904 |

三点必须写下来：

1. **`cota-qa-live` 是"把门项做成数值有效"的那个臂**：
   它的说明是"gate made numerically effective: FP32 transport path and 16x gate learning rate"。
   **这正是 §2 证明本文所有臂缺的那一块**——
   本文所有臂的 `gate_multiplier` 是 0，而 `cota-qa-live` 是 1，**并且**用了 FP32 传输路径
   （`transport_precision='fp32'`），**并且**给门项 16 倍学习率
   （`transport_gate_lr_multiplier: 16`）。
   **这三条正好对应源码第 90–101 行注释里说的那个问题**：
   BF16 autocast 会把门项乘子抹掉（`|m − 1| < 2^-9` 就没了），所以必须走 FP32 路径。

2. **匹配 LoRA 对照（`lora-r12`，r12/alpha24）也从未训练。**
   这是 `CLAUDE.md` 明确要求的名字（"匹配 LoRA 为 r12/alpha24，CoTA 为 r8/alpha16，
   scale 都为 2"），**本轮核对的 30 个 checkpoint 里没有它**。
   **所以本文的层段结论是"CoTA 配置的低秩更新 vs 冻结基座"，不是"CoTA vs 匹配 LoRA"。**
   论文**不能**声称优于或持平于匹配 LoRA。

3. **`lora-r8`（r8/alpha16，可训练参数 1,179,648）与本文的多层臂
   （`A-all`：1,179,936）几乎完全同参数量**——
   差 288 个参数，正好是 36 层的 8 个 gate。
   **这就是一个现成的、参数匹配的对照臂**，而且它的配置已经写好了。
   **如果只补一个训练，就该补这个**（在 IEMOCAP Session 4 上，1 个臂 ≈ 0.15–0.22 GPU 小时）。

**结论**：本文现在的定位是**分析论文**，证据全部来自**已训练的那 30 个臂**；
**`cota_review` 那一族是"方法侧的对照实验"，一次都没跑过**。
论文如果想声称任何关于 CoTA 传输机制的东西，
**必须先训练 `cota-qa-live` 和 `lora-r12`（以及 `lora-r8` 作为参数匹配对照）**，
这是下一步唯一的、真正需要 GPU 训练的建议（成本约 1 GPU 小时 × 3 个臂）。

## 9. 没有做的事

- **没有重新训练任何臂**，没有验证"传输项若启用会怎样"。
- **没有核对 `experiments/cota_review/` 那批 `gate_multiplier=1.0` 的结果**——
  它们不在本文分析链上，本轮只核对了它们的配置存在。
- **没有检查 `down`/`up` 的实际位移量**：仓库只记了 `ab_init_sha256`（A+B 拼接的哈希），
  **没有保存初始张量本身**，所以"移动了多少"算不出来。
  本轮给出的是**每个因子的最终范数**（`down` |·| ≈ 1.69–2.02，`up` |·| ≈ 0.27–0.62，
  `gate` = 0），**不是位移**。这一点必须写清楚，不能拿范数当位移讲。
- **位移的方向没有分析**：本轮只算了位移的**量**，没有算它指向哪里。
  方向由第 4、5 章的分析负责。
- **没有检查 `experiments/cota_review/` 的结果**（见 §6.3）。

## 8. **一个零成本的方法论结果：本文的 44 个臂就是普通 LoRA**

这一条比"传输项是 no-op"更强，而且它可以**在论文正文里直接说**。

`checkpoint_audit.py` 的结果（全部历史臂）：

```
saved factors        down x36, gate x36, up x36
```

**每层只有三个因子。** 没有 `transport_up`（独立 C），没有 `gate_weight`（上下文门权重）。
所以历史臂是**双重缺席**：

| 通路 | 历史臂的状态 |
|---|---|
| 共享门项 `gate * extra` | 乘子 0.0，**恒等 no-op** |
| 独立 C `F.linear(extra, transport_up)` | **因子不存在** |

**CLAUDE.md 写的"完整关闭传输需关闭共享门项和独立 C 项"，历史臂两项都关了。**
这不是"部分关闭"，是**完整关闭**。

**推论：历史臂在数学上与「普通 r=8 LoRA（alpha 16、scale 2）」完全等价。**

**这不是本文的缺陷**——本文要测的就是"低秩更新放在哪一层"，
而这恰好是普通 LoRA 的问题。**但正文必须写清楚**，
否则整篇论文会被读成在测一个它并没有测的方法。

### 8.1. 新的零成本测量：`research/tools/transport_effect.py`

**问题：** 在数值真正生效的配置下，传输项**到底改变了什么**？

**做法：** 同一套权重、同一批真实音频、同一批真实问题，**打两遍分**：
一遍传输项开着，一遍**把整个传输项关掉**，比较两遍的答案。

> **⚠ 这一节的冒烟读数是错的，已经作废（2026-11-28 晚修正）。**
> 原来"关掉"那一遍只把**门乘子**设成 0，**而独立 C 不经过门**，
> 所以那一遍比较的是**传输项和它自己**，必然"什么都没变"。
> **现在 OFF 那一遍同时做两件事：乘子置 0 且独立 C 置 0，测完原样恢复。**
> **下面那段 "0 of 8" 不能引用**，修正过程见
> `notes-20261128-delivery-status.md` §7.4f 和
> `experiments/ms_swift_librispeech/tests/test_transport_off_switch.py`（4 个测试）。

**修正后的实测（16 行训练、64 行评测，MMAU Test-mini）：**

```
rows: 64
accuracy with the transport term live: 76.56%
accuracy with the transport term off:   75.00%
rows whose option letter changed: 1 of 64
```

**第一次真正的读数：传输项是活的，但很弱。**
64 行里只改了 1 行的答案字母，准确率差 **+1.56 pp**。

**这个数必须照原样写进论文，而且必须带上它的三重限制：**
1. **这是 16 行训练、2 步的冒烟配置**，不是完整训练；
2. **只有 64 行**，1 行翻转的区间极宽，**这个 +1.56 pp 不能当效应量用**；
3. **冒烟配置下 `up` 和 `gate` 几乎没动**（C 的 |.| ≈ 15 是在 C 上，
   而门项 max |gate| ≈ 1.2e-3）。

**所以正确的说法是："在数值真正生效的配置下，传输项确实会改变输出，
但在一个只训练了两步的配置上，这个改变小到只影响 64 行里的 1 行。
完整训练下它有多大，由 Q7 回答。"**
**不能说的是"传输项不起作用"——那是修好之前的那个无效比较得出的。**

**它同时给出了一个此前没人量化的观察：**

- `transport_up`（C）在 8 步之后 |.| ≈ **15**
- 门项 `gate` 在 8 步之后 max |gate| ≈ **1.2e-3**

**而 C 这一条通路上没有门项**（`_project` 里 C 直接加到 update 上）。
所以**真正起作用的是独立 C，不是那个条件门**。

**这纠正了一个可能的误读：**
"CoTA 的传输机制"不是一个整体，
**其中有两条独立的通路，量级差几个数量级。**
只测条件门会把功劳记错地方。

---

## 9. Q7 的门项可训练性：一个必须先查清楚的点（2026-11-29 复核）

**`cota-qa-live` 的配置是 `gate_init=0.0`，而 `_SharedAtoms` 里 `up` 也是零初始化的
（PEFT 约定）。所以在第 0 步，门项的梯度恰好是 0。**
**如果不查这一步，一次 1 GPU 小时的训练可能白跑。**

**实测（`research/tools/` 里的等式复现，格式 8 的 `_SharedAtoms`）：**

| 时刻 | `grad[down]` | `grad[up]` | `grad[gate]` | `grad[transport_up]` |
|---|---:|---:|---:|---:|
| 第 0 步（gate=0, up=0, C=0） | **0.000e+00** | 1.055e+01 | **0.000e+00** | 8.928e+00 |
| up 与 C 变成非零之后 | 4.840e+00 | 1.055e+01 | **2.326e-01** | 8.928e+00 |

**读出来的三件事：**

1. **门项是可训练的，不是结构性地死的。**
   `up` 和独立 C 一旦变成非零，`grad[gate]` 立刻非零（2.3e-1）。
   **原因是门项只乘在 `extra` 上，再过 `up`：
   `d(loss)/d(gate) ∝ upᵀ · d(loss)/d(transport)`，
   而 `up = 0` 时这一项正好为 0。**
   **所以"门项能不能学"取决于 `up` 有没有先动起来，而 `up` 的梯度是 `2.3e+1` 量级、立刻就有。**
2. **第 0 步 `grad[down]` 也是 0**（因为 `up = 0`，`d/d(down) ∝ up`）。
   **所以第 0 步只有 `up` 和 `C` 在动。**
   **这和普通 LoRA 的 PEFT 约定完全一样，不是 CoTA 特有的问题。**
3. **这解释了历史臂为什么门项没有优化器状态**：
   **`gate_multiplier = 0` 让门项彻底不参与前向，所以从来没有梯度，
   所以 Adam 从来没有为它分配 `exp_avg`/`exp_avg_sq`。**
   **这是同一个事实的第二个独立证据（第一个是源码里乘子为 0 的那一行）。**
   **而 `cota-qa-live` 用的是 `gate_multiplier = 1`，所以它会拿到梯度。**

**对 Q7 的直接影响：**
- **训练本身不会因为门项零初始化而死掉，第 1 步之后门项就有梯度了。**
- **但 16 倍门项学习率是必要的**：门项的梯度量级比 `up` 小（0.23 对 10.6，
  差约 45 倍），**而门项的初值是 0，所以它要走的路比别的参数长。**
- **Q7 脚本里的门项存活检查（`gate-live`）是必须保留的**：
  **它检查的是**训练后**的 checkpoint，所以它能直接回答"门项到底有没有活"。**
  **这是这次唯一一次训练能不能兑现"本文对传输机制说一句话"的判据。**

**一条不能忘的边界：**
**即使 Q7 跑完，`cota-qa-live` 测的也只是"一个带传输项的适配器 vs 匹配 LoRA"，
不是"传输项本身"——因为独立 C 那条通路不过门，
所以如果 Q7 显示有增益，那是"门控项 + 独立 C"这个组合的增益，
不能单独归给条件门。**

---

## 10. Q7 的判据有一个无法执行的成分，以及它为什么其实不阻塞（2026-11-29 复核）

**判据原文（`experiments/cota_review/run_comparison.sh` 第 34–35 行）：**
> On the corrected baseline (the label-free class-marginal correction of the frozen base, the
> same correction used throughout the analysis)

**这个"校正在基座上"在 AQA/MMAU 上是没有定义的，而这是一个真实的问题，不是措辞问题。**

**为什么没有定义：**
无标签的类别边缘校正是为一个**有固定类别集**的任务写的
（`research/tools/emotion_prior_all_arms.py` 里的四个情感 / CREMA-D 的六个情感）。
**它的工作方式是：把四个选项的 log 概率重新索引到情感轴上，
再在情感轴上减去一个每情感一维的先验偏移。**
**AQA 根本没有情感轴：每道题的选项都不一样，类别是题目自己的。**
**所以这个校正没有 AQA 版本。**

**但它不阻塞判据执行，理由是一个测量，不是一个假设：**
**判据真正要防的东西是"这个增益只是选项字母先验的产物"。**
**这个可以用一个更强的量来测：固定字母重映射的上限。**
**`research/tools/aqa_letter_prior.py` 已经把它算出来了：
在 MMAU 上，每个域、每个臂的上限都是 0.00 pp。**
**上限是"用金标选出的最佳字母置换"，
所以任何无标签校正都不可能超过它——上限为 0 就意味着这类校正一个点也拿不到。**

**独立复算（`research/tools/three_arm_comparison.py`，`--check-prior`）：**

| 臂 | 重映射前 | 重映射上限 | 差 |
|---|---:|---:|---:|
| `frozen-base` | 74.38 | 74.38 | **+0.00** |
| `AQ-all` | 71.67 | 71.67 | **+0.00** |
| `AQ-first4` | 72.30 | 72.30 | **+0.00** |
| `AQ-mid4` | 71.44 | 71.44 | **+0.00** |

**结论：在 AQA/MMAU 上，校正后的基座和未校正的基座是同一个数，
所以判据可以直接在普通准确率上执行，而它说的是同一件事。**
**这一条必须写进 Q7 的脚本注释里，否则读判据的人会以为基座被悄悄换过。**

**还有一个必须补的东西：判据要的对比，仓库自己的 summary 算不出来。**
**`experiments/hearside_pilot/aqa.py` 的 `PAIRS` 是写死的 `AQ-*` 家族，
所以三个新臂各自有"对冻结基座"的对比，但彼此之间没有对比。**
**而判据要的是 `cota-qa-live` 对 `lora-r12`。**
**所以 `research/tools/three_arm_comparison.py` 补上这一条：
音频片段聚类 bootstrap、双向对比、以及按预声明读法的判定。**

**一条工具上的坑，必须记下来：**
**重映射上限的方向很容易写反。**
**正确���映射是把模型的回答字母置换后落到金标上；
如果误写成置换"答案槽位"，上限会变成 100%，
那是一个没有意义的数字，而且它会看起来像"先验伪影能解释一切"。**
**这个坑已经踩过一次并被测试挡住**
（`research/tools/test_three_arm_comparison.py` 里有一个"必须能返回正数"的用例）。**

---

## 11. Q7 的三臂设计复核：参数计数核对过了（2026-11-29）

**在花掉那唯一一次训练之前，把 Q7 头里写的每一个数字都核了一遍。**

**(一)参数计数（直接从 checkpoint 的张量读，不是从公式推的）：**

| 臂 | 可训练参数 | 来源 |
|---|---:|---|
| `AQ-all`（历史臂） | **1,179,936** | checkpoint 实读 |
| 其中门项 | 288（36 个门，每个 8） | checkpoint 实读 |
| 去掉门项 | **1,179,648** | checkpoint 实读 |
| `lora-r8` | 1,179,648 | 公式（r8 × 2048 × 36 层 × 2） |
| `lora-r12` | 1,769,472 | 公式 |
| `cota-qa-live` | 1,769,760 | 公式（多了独立 C：2048 × 8 × 36） |

**所以头里那句"`lora-r8` 的 1,179,648 对历史臂的 1,179,936，
差别正好是 36 个 8 个的门项"是对的。**
**这意味着 `lora-r8` 真的是参数匹配的对照：
它和历史臂的差别只在那 288 个（现在能学了的）门参数上。**

**(二)目标模块一致：三个臂都落在 `o_proj` 上，36 层。**
**`ordered_projections` 的默认值是 `('o_proj',)`，
而模板 `AQ-all.json` 和 Q7 生成的三份配置都没有写 `target_modules`，
所以两边用的是同一个默认值，层数也都是 36。**
**这一条不核的话，"只有适配器不同"这个前提就站不住。**

**(三)一个必须写下来的记账问题（不影响判据，但影响解读）：**

**`cota-qa-live` 的参数比 `lora-r8` 多 590,112 个
（1,769,760 对 1,179,648），因为它有独立 C 那条通路（2048 × 8 × 36 = 589,824）。**
**所以如果 Q7 显示 `cota-qa-live` 赢了，它赢的原因可能不是"传输机制"，
而是"多了 59 万个参数"，或者两者都有。**

**这正是 `lora-r12` 存在的意义：**
**`lora-r12` 是 1,769,472 个参数，和 `cota-qa-live` 的 1,769,760 只差 288
（还是那 36 个门）。**
**所以三臂的读法是这样的：**

| 比较 | 隔离的是什么 |
|---|---|
| `cota-qa-live` vs `lora-r12` | **传输机制本身**（参数量几乎相同，差 288） |
| `cota-qa-live` vs `lora-r8` | 传输机制 **加上** 多出来的 59 万参数 |
| `lora-r12` vs `lora-r8` | 纯参数量（1.77M 对 1.18M），没有传输机制 |

**预声明的判据用的是第一个比较，这是对的，
而且三个臂一起跑才让第二个和第三个比较也有意义。**
**判据没有改，但它必须在读数时把 `lora-r12` 那一列一起报出来，
否则"传输机制赢了"这句话会被审稿人直接质疑成"参数量赢了"。**

**(四)数据与协议一致：训练集和验证集是历史臂用的同一对
（`/root/autodl-tmp/r1-aqa/data/pilot-01/{train,dev}.jsonl`），
配置由 `AQ-all.json` 模板复制后只换适配器字段，
其余（模型、revision、轮数、学习率）不动。**

---

## 12. **第四个缺陷：Q7 那个臂的 FP32 路径会被静默丢掉（2026-11-29，训练前抓到）**

**这是本轮抓到的最要命的一个，因为它会让唯一的训练臂测不到它要测的东西，
而且不报任何错。**

**`cota-qa-live` 的配置里写了 `transport_precision='fp32'`，
而 Q7 脚本自己的注释说这条"不是可选的"。**
**但这条设置从来没有生效过。**

**源码上的推理链（三步，每一步都能核）：**

| 步骤 | 源码位置 | 行为 |
|---|---|---|
| 1 | `swift_asr_ta_runtime.py:208` | `set_transport_gate` 里：`format_version = max(version, 8 if independent else 9)` |
| 2 | `swift_asr_ta_runtime.py:129` | `enable_transport_up` 里：`format_version = max(version, 6)`，并把 `independent_transport_up` 置为 True |
| 3 | **`plugin.py:55-56`** | **`if cfg['format_version'] == 9: set_transport_signal(...); set_transport_precision(...)`** |

**所以：`independent_transport_up=True` ⇒ 版本 8 ⇒ `set_transport_precision` 从不被调用
⇒ `branch.transport_precision` 停在类构造函数里的默认值 `'autocast'`。**

**为什么这是致命的而不是无关紧要的：**
**Q7 脚本的头里写着"FP32 这条路不是可选的"，
理由是源码自己的注释：BF16 autocast 会把任何与 1 相差小于 2⁻⁹ 的乘子抹掉。**
**而门项恰好就是那种乘子。**
**所以那个臂本来要测的"门项在数值上有没有效应"，
在 autocast 下根本测不出来——它测的是一条已经被抹平的通路。**

**修复：把 `independent_transport_up` 改成 False。**
**这样版本变成 9，`set_transport_precision` 被调用，FP32 路径活着。**
**代价是 590,112 个参数（独立 C 是 2048 × 8 × 36）。**

**修复后的参数账（这三个数现在有明确分工）：**

| 比较 | 参数量差 | 隔离的是什么 |
|---|---:|---|
| `cota-qa-live` vs `AQ-all`（历史臂） | **0** | **纯机制** |
| `cota-qa-live` vs `lora-r8` | 288（36 个门） | **纯机制**（同秩对照） |
| `lora-r12` vs `lora-r8` | 589,824 | **纯参数量**，没有机制 |

**这个修复反而让实验更干净了：**
**修复前 `cota-qa-live`（1,769,760）和 `lora-r12`（1,769,472）只差 288，
但它同时多了一个"独立 C 绕过门"的结构变化，
所以那 288 的差并不干净；**
**修复后 `cota-qa-live`（1,179,936）和 `AQ-all`（1,179,936）完全一致，
所以"机制 vs 无机制"这一对比是零参数差的。**

**一条必须写进论文的方法学说明：**
**"独立 C 在格式 8 下不被门控"这个已��事实，和"格式 8 下 `transport_precision` 被丢弃"
这个新的事实，是同一个版本号规则的两面。**
**而这个缺陷的形态和之前抓到的三个一样：**
**不是代码报错，而是"设置被静默忽略"，所以只能靠读版本号规则才能发现。**

---

## 13. Q7 的整条链逐环验证（2026-11-29，训练前）

**在把 GPU 交给那一次训练之前，Q7 的每一个环节都用源码自己的函数核了一遍。**
**下面每一行都是跑出来的，不是读出来的。**

| 环节 | 怎么核的 | 结果 |
|---|---|---|
| 门项可训练 | 真实 `_SharedAtoms`，第 0 步和 `up` 非零后各做一次 backward | 第 0 步梯度为 0，之后非零 |
| FP32 路径可达 | 调源码自己的 `set_transport_gate` / `set_transport_signal` / `set_transport_precision` | **旧配置版本 8，设置被丢弃；新配置版本 9，`transport_precision='fp32'`** |
| 条件门会建 `gate_weight` | `set_transport_gate` 里 `mode != 'static'` 时建 | **建了，形状 (rank, rank)** |
| 16 倍门项学习率有目标 | `scale_transport_gate_lr` 跑一个同名的替身模型 | **分成两组：`(8,)` 的 gate 留在 1e-4，`(8,8)` 的 gate_weight 到 1.6e-3** |
| 三臂的参数计数 | 从 checkpoint 的张量读 + 公式 | 1,179,936 / 1,179,648 / 1,769,472 |
| 目标模块一致 | `ordered_projections` 的默认值 | 两边都是 `o_proj`，36 层 |
| 判据要的对比能算 | 新工具 `three_arm_comparison.py` | **仓库自己的 summary 算不出来（`PAIRS` 写死）** |
| "校正后基座"不需要 | 固定字母重映射的上限 | **MMAU 上每个域每个臂 0.00 pp** |

**最后一条链上还有一处必须记住的分工（不是缺陷，是设计）：**

**16 倍学习率乘的是 `gate_weight`（那个 rank × rank 的条件门矩阵），
不是 `gate`（那个 rank 长的共享门向量）。**
**两者是不同的参数：**
- **`gate`**：共享门向量，乘在对比信号上，**每一个秩分量一个数**；
- **`gate_weight`**：条件门的矩阵，产生 `2·sigmoid(W·f)` 这个**逐位置**的乘子，
  **零初始化时恒等于 1.0**。

**所以 Q7 那个臂测的是"条件门能不能学出逐位置的差异"，
而共享门向量的学习率是普通学习率。**
**这不影响判据（判据比的是 `cota-qa-live` 对 `lora-r12`），
但读那个臂的中间量时必须知道这两者的区别。**

---

## 14. 第四个缺陷的连带动坏了"门项存活检查"（2026-11-29）

**修好第四个缺陷（去掉独立 C）之后，`research/tools/transport_effect.py` 就坏了，
而它恰好是 Q7 跑完以后必读的三件事之一。**

**原因：那个工具是按"有没有独立 C"来找传输模块的：**
```
modules = [... if hasattr(module, 'transport_up') and module.transport_up is not None]
if not modules:
    raise SystemExit('this checkpoint has no independent transport branch (C), so the '
                     'transport term cannot be switched off and on for comparison')
```
**而 `cota-qa-live` 恰恰不能有独立 C——有的话就退回版本 8，FP32 路径又没了。**
**所以这个工具会在它唯一要检查的那个臂上直接退出。**

**这不是"工具太严"，是"工具的判据和修好的配置对不上"。**
**而且它暴露了一个更深的东西：判据（有没有独立 C）和机制（门项本身是不是活的）
本来就不是一回事。**

| 配置 | 门项乘子归零后 | 还需要额外关掉什么 |
|---|---|---|
| 有独立 C | **输出不变**（`_project` 把 `F.linear(extra, transport_up)` 加在门外面） | 独立 C 必须一起清零，否则是拿项和自己比 |
| 无独立 C | **输出改变**（`_fp32_transport` 只算门控乘积） | 不需要，门项乘子就是全部 |

**修法：按 `transport_gate` 找模块（那是运行时真正设置的开关），
而不是按 `transport_up` 找；有 C 就一起清零，没有 C 就只清门项乘子。**
**并且工具现在会把"有 C / 无 C"打印出来，让读数的人知道自己读到的是哪一种。**

**回归测试：`research/tools/test_transport_effect.py`，7 个测试，用的是真实的 `_SharedAtoms`，
其中两个直接测上面那张表的两行。**

**这条的教训和第四个缺陷是同一条：**
**每一次"为了让某个臂生效"而改配置，都要回去看有没有别的工具假设了旧配置。**

---

## 15. 第五个缺陷：AQA 替身检验的分析步骤第一次跑就崩了，而队列记的是 "ok"（2026-11-29）

**Q6（P5 替身检验）跑完了，65 分钟的 GPU 部分全部成功
（五个臂的选项 logits 都抽出来了），但最后一步分析崩了，
而队列把这一步记成 "ok"——因为脚本只 log 不 fail。**

**三个独立的错误，一个"报告了没有意义的数"，还有一个"文件根本没写"。**

### 15.1 一个偏置向量套不住所有行

**AQA 的选项数不是一种：测试集里有 2、4、5、8 个选项的行，logits 补齐到八列、尾部是 `-inf`。**
**而 `fit_rule` 按"所有行选项数相同"来写（它的 docstring 就是这么说的，写错了），
所以 `bias` 的长度是 `n_options.max()`，跟八列的 logits 加不起来：**
```
ValueError: operands could not be broadcast together with shapes (1904,8) (4,)
```
**改成按选项数分别拟合。**

### 15.2 规则被加在了它拟合的那一半上

**这个错更隐蔽：规则在一半的问题上拟合，却要拿去另一半上评分，
所以它必须"搬运"。而把逐行的偏置数组直接加到另一批行上，长度又不一样：
```
ValueError: operands could not be broadcast together with shapes (1888,8) (1904,8)
```
**改成返回"选项数 → 偏置向量"的字典，再用 `apply_rule` 按行自己的选项数施加。**

### 15.3 冻结基座没有第一个算

**`sorted()` 把 `AQ-all` 排在 `frozen-base` 前面，所以对比的基线是 `None`：
```
TypeError: unsupported operand type(s) for -: 'float' and 'NoneType'
```
**强制把冻结基座排在第一个。**

### 15.4 报了一个没有意义的"份额"

**MMAU 上这些臂的增益是负的（迁移为负），所以"份额"是负除负，
读出来是很大的正数（101.3%），而实际上替身什么也没重建。**
**现在增益非正时不给份额，只给带符号的数。**

### 15.5 摘要文件根本没写

**工具接受 `--output` 但从没用过它，所以脚本最后那句
`[ -f "$RUN/summary/aqa-surrogate.md" ] && cat ...` 永远不执行，
一次"跑完"的分析在磁盘上什么也没留下。**

### 15.6 队列把失败的步骤记成 "ok"

**脚本对分析失败只 log 不 fail，而队列只看退出码。**
**现在分析失败会 `stop` 整个步骤，而且摘要文件不存在也会 `stop`。**

**回归测试：`research/tools/test_aqa_surrogate.py`，5 个测试。
**修好之后**没有重跑 GPU**（65 分钟的 logits 已经在盘上），只重跑了 CPU 的分析步骤。**

**这条和前面的教训是同一条：**
**每一步都要有一条"它真的成功了吗"的检查，而不只是"进程退出了 0"。**
**前三步（训练、抽 logits、分析）里，只有第三步没有这道检查。**

---

## 16. Q7 跑起来之后核的三件事（2026-11-29 05:35）

**Q7 在 05:04 自动开跑（队列退出后 `run_after_queue.sh` 启动的），
`lora-r12` 16 分钟训完，`lora-r8` 在训。**
**趁等待核了三件事，都用实测而不是读代码。**

### 16.1 `lora-r12` 的参数计数和预声明的账一模一样

```
lora-r12: 1,769,472 trainable params（脚本头里写的就是 1,769,472）
best step 128
```
**从 checkpoint 的张量读出来的，和预声明的账一字不差。**

### 16.2 `lora-r8` 其实是 `AQ-all` 的严格匹配对照

**逐字段比了脚本生成的配置和历史臂 `AQ-all` 的配置：**
```
training  same=True      generation  same=True     model         same=True
model_revision same=True  model_type same=True     objective     same=True
patience   same=True      task        same=True
```
**连 seed 都是一样的 42，data_seed 也是 42，学习率、步数、batch、warmup、调度器全一样。**
**所以 `lora-r8` 和 `AQ-all` 之间的差别就是"那 36 个门项"，
不是别的。这让 `cota-qa-live` 对 `AQ-all` 的对比成为一个零参数差的对比。**

### 16.3 两个 LoRA 配置里没有混进传输字段

```
lora-r12: {'rank': 12, 'alpha': 24, 'last_n': 36}    methods: ['lora']
lora-r8:  {'rank': 8,  'alpha': 16, 'last_n': 36}    methods: ['lora']
```
**没有 `transport_gate`、没有 `gate_multiplier`、没有 `independent_transport_up`。
**这是"诚实配置"的要求：训练器只在 `method == 'ta-lora'` 下读这些字段，
留着它们会让配置说谎它到底训了什么。**

**还有一件已经确认的：`cota-qa-live` 的配置里
`independent_transport_up: false`，也就是第四个缺陷的修复在这次训练里生效
（版本 9，FP32 路径是活的）。**

### 16.4 参数账目从 checkpoint 里逐个核过，一分不差

```
lora-r12   1,769,472   预期 1,769,472   一致   best_step 128
lora-r8    1,179,648   预期 1,179,648   一致   best_step  96

AQ-all（历史臂）          1,179,936
  其中门项                      288   （36 个门 × 8）
  去掉门项                1,179,648   = lora-r8 的数字，一致
```

**所以那三列对比的"参数账"是精确的，不是约数：**

| 对比 | 参数差 | 隔离的是什么 |
|---|---:|---|
| `cota-qa-live` − `AQ-all` | **0** | 只有机制（同样 36 个门） |
| `cota-qa-live` − `lora-r8` | **288** | 机制本身（同样 36 层的低秩更新） |
| `lora-r12` − `lora-r8` | **589,824** | 只有参数规模（没有机制） |

**这三个数在跑之前就写在脚本头里了，跑完对上了。**

---

## 17. 门项第一次真的训了（2026-11-29 05:50）

**`cota-qa-live` 训完了（13 分钟，best step 96）。这是本项目历史上第一次
有一个门项真的拿到过梯度。**

**三个臂的门项状态（从 checkpoint 的优化器状态读出来的）：**

| 臂 | 参数数 | 门项数 | **门项有优化器状态** | down/up 有状态 |
|---|---:|---:|---:|---:|
| `cota-qa-live` | 144 | 36 | **36/36** | 108/108 |
| `lora-r12` | 72 | 0 | 0/0 | 72/72 |
| `lora-r8` | 72 | 0 | 0/0 | 72/72 |

**对照：历史的 `AQ-all` 的门项张量是 288 个值，全部精确等于 0（0/288 非零）。**
**所以这一栏是本项目第一次从 0/36 变成 36/36。**

**门项的数值：**

| 张量 | 形状 | 最大绝对值 | 非零 |
|---|---|---:|---:|
| `gate`（共享门向量） | (8,) × 36 | 6.732e-03 | 288/288 |
| `gate_weight`（条件门矩阵） | (8, 8) × 36 | **7.569e-02** | 2304/2304 |

**两个传输参数都是活的，而且条件门矩阵比共享门向量大一个数量级。**
**这和"16 倍学习率乘的是 `gate_weight`"是一致的。**

**但是传输项的实际效果非常小——这才是关键的一条：**

```
accuracy with the transport term live: 73.44%
accuracy with the transport term off:   73.44%
rows whose option letter changed: 1 of 64
```

**64 行里只有 1 行的选项字母变了，准确率一个点都没动。**

**这一条必须这样读，不能读成"传输机制起作用了"也不能读成"它没起作用"：**
- **不能说它"有效"**：1/64 行的字母变化，方向是任意的，统计上什么都说明不了。
- **也不能说它"无效"**：门项确实训练了（36/36 有状态），数值确实非零，
  机制确实跑在数值上；只是它的**影响被普通的低秩更新淹没了**。
- **正确的说法是：**"传输项第一次被真正训练了，而它的效应在这个配置下
  小到只能改动 64 行里的 1 行。"**这是一个关于机制规模的结果，
  不是关于机制有没有用的结果。**
- **而且这正好是脚本头里写好的那句话：**"一个存在但不起作用的项是一个要报告的结果，
  不是要藏起来的 bug。"

**这一条对论文的意义（要写进第 3 章）：**
**本文测量的是"低秩更新放在哪几层"，而"传输机制本身"这条线
在这次运行之后仍然没有被有效地测到——不是因为它没跑，是因为它跑得太弱。**

**把样本量从 64 加到 200，比例没有变：**
```
rows: 200
accuracy with the transport term live: 83.00%
accuracy with the transport term off:   83.00%
rows whose option letter changed: 1 of 200
```
**所以这不是小样本的偶然，是机制的效应量本身就在 0.5% 上下。**
**这一点很重要，因为它把"传输机制被普通更新淹没了"从一句推测变成了一句测量。**

**同一类静默失败在 Q7 脚本里也有，一并修了：**
**summary 步骤原来是 `|| log "the summary failed"`，失败也退出 0。
**现在失败会 `stop` 整个脚本，而且 summary 文件不存在也会 `stop`。**
**这个模式（"进程退出了 0"当作"这一步成功了"）在这个项目里已经出现过四次，
所以列成一条规矩：每一步都要检查产物本身，不是检查退出码。**

---

## 18. `lora-r8` 和历史臂 `AQ-all` 收敛到了逐比特相同的解（2026-11-29 06:25）

**这是今天最有力的一条内部一致性证据，而且它不是预先设计的——是核出来的。**

**背景：`lora-r8` 是按预声明写的严格匹配对照**
**（协议字段逐个相同，连 seed 都是 42，见 §16.2），
唯一的差别是它没有那 36 个门项（288 个参数）。**

**核到的结果：**

| 比较 | 结果 |
|---|---|
| MMAU 上的准确率 | `lora-r8` **72.10%**，`AQ-all` **72.10%** |
| 3,946 行的答案字母 | **100.00% 完全相同**（逐行比，不是比总数） |
| 训练出的权重（36 层的 `lora_A` vs `down`，`lora_B` vs `up`） | **最大绝对差 0.000e+00，逐比特相同** |

**这说明三件事：**

1. **那 288 个门项参数在历史臂里确实是完全惰性的。**
   **去掉它们以后，优化器走的是同一条轨迹、收敛到同一个点。
   **这是"历史臂就是普通 LoRA"这个结论的最强证据形式——
   不是"代码上看起来是"，是"训练结果一模一样"。**
2. **整个测量链是可信的**：训练脚本、随机种子、数据顺序、优化器、评估，
   在两个独立的运行里给出一致的结果，而且这次运行是四个月前那次运行的复现。
3. **它让 `cota-qa-live` 对 `AQ-all` 的对比成为一个零参数差的对比：
   两个臂的参数数都是 1,179,936，差别只有"门项是不是活的"。**

**顺便这也让 `cota-qa-live` 对 `lora-r8` 的对比变得干净：
差 288 个参数（门项），而这两个臂的低秩更新部分收敛到了同一个解。**

---

## 19. 一次自伤：脚本在运行的时候被改了（2026-11-29 06:44）

**Q7 的最后一步报了 `line 319: e: command not found`，退出码 1。**
**原因是我自己：我在脚本运行期间把 summary 那一步从"只 log 失败"改成"失败就 stop"，
而 bash 是按字节偏移读脚本的——脚本一变，后面还没执行的行的偏移就全错位了。**

**这次运气好：summary 已经在出错之前写好了，存档也打完了，
三个臂的训练和评分结果都在盘上，没有损失。**
**但这暴露了这条流水线的一个真实危险： unattended 运行期间不能改脚本。**

**规则（写下来，以后照做）：**
1. **正在跑的脚本一律不改。** 要改就等它跑完，或者先复制一份再改。
2. **改完先 `bash -n` 检查语法**，再提交。
3. **改了之后要确认退出码的含义**：**这次退出 1 是"我改坏了"，
   不是"实验失败"。** 两者的区别在日志里看得出来
   （`command not found` 和真正的错误长得不一样）。

**这一条和 §15 那一类"静默失败"正好相反：**
**那一次是失败被藏起来了，这一次是失败被放大成了一个假信号。**
**两种都要在读日志时区分开：**"脚本自己报的错"和"环境/编辑造成的错"不是一回事。**

---

## §20 · 我自己毁掉了一次运行的输出，以及由此修掉的缺陷（2026-11-29）

**发生了什么：** 同分布替身检验第一次跑（`hearside-avqa-surrogate-20261129-075018`），
我怀疑输出目录"出现又消失"，于是往 `$RUN/logits/frozen-base/mcq/` 里放了三个
名为 `done.json` / `logits.npy` / `rows.jsonl` 的**占位文件**，
想看看在不在的删除者会抓到它们。

**结果：那个抽取进程在 08:25:30 刚把真实的输出写完，
我的占位文件在 08:26:01 覆盖了它。冻结基座的 logits 没了，第一次运行作废。**

**我犯的两个错误：**
1. **在别人的输出目录里做实验。** 要验证"谁在删除"，应该用一个新的目录，
   而不是往正在写的目录里塞东西。
2. **用"目录在/不在"这种否定信号去推断。**
   `/root/autodl-fs` 是 **FUSE autofs 挂载**，我看到的是**陈旧的目录列表缓存**，
   而工具只在全部跑完之后（08:25:30）才写文件——
   **中间那个目录从来就不存在过，我 07:59 看到的"出现"是缓存的假象。**
   换句话说：**"消失"这个现象是我自己制造的观察误差，不是被删除。**

**由此暴露的真正缺陷（这才是有价值的部分）：**
脚本只检查**文件存在**，不检查**文件内容**。
**所以三个 6 字节的占位文件能冒充一次抽取。**
这正是这个仓库反复出现的模式——"步骤成功"不等于"步骤产出了该产出的东西"。

**修复：** 加了 `validate_logits()`，把产物读回来核对：
- 行数与清单一致；
- **抽取出的行 id 与清单逐行按序一致**（最强的检查，能抓住"对着别的清单抽的"）；
- 每行自己那 n 个选项的 logit 全部有限；
- n 之后的填充列全部是 -inf；
- `done.json` 的行数与之一致。

**四种损坏全部被抓住**（在已知良好的 Q6 输出上做的注入实验）：
占位文件、截断的 logits 数组、**行序被打乱**（这个是被"填充列有限"抓住的，
因为行序错了以后每行的 n 就不再对应）、logits 里的一个 NaN。

**教训（和 §19 一起构成两条）：**
**§19：不要在运行中改脚本。**
**§20：不要在别人的输出目录里做实验，也不要用否定信号（"东西不在了"）当证据。**
**两者都是同一个根因：用间接的、间接的观察去代替直接检查产物。**

---

## §21 · 逐类别表重算时挖出的第六个缺陷：重复选项只认第一个位置

**怎么发现的：** 重算 AVQA 逐类别表时，我手算的 `AQ-all-s44` 的 `Happening` 增益是
**+9.1**，而仓库工具给的是 **+9.2**。差 0.1 pp，所以逐个查。

**原因：** `research/tools/category_shift.py` 用
`row['choices'].index(row['gold_text'])` 重算 gold 字母，
**只取第一个匹配**。而留出 AVQA 的清单里有
**92 行选项含重复文本**，其中 **48 行的重复项恰好就是 gold**。
这时候同一个选项文本出现在两个位置上（比如 `['Shooting', 'Nailing', 'skiing', 'Shooting']`，
gold 是 `Shooting`），**两个位置都是正确答案**。

**两个口径不一致：**
- **评测代码（权威）：** `experiments/ms_swift_aqa/evaluate.py::correct_letters()`
  返回**所有**文本等于 gold 选项的字母（`['A', 'D']`），
  `is_correct = prediction in correct_letters`。
- **类别工具（错）：** 只取第一个，于是把答对第二份副本的答案判成错。

**影响：** 逐类别表里 **3 个格子偏大 0.1 pp**
（`AQ-all-s44` 的 `Happening` +9.2→+9.1、`AQ-first4` 的 +8.1→+8.0、
`AQ-first4-s44` 的 +8.4→+8.3）。**极差和 Spearman 都不变**，
**中心论点不受影响。** 骨架已改。

**已修：** 工具改为优先读预测里的 `correct_letters`，
没有这个字段时退回到"所有文本等于 gold 的字母"。
**两个新测试都对着旧代码验过：旧代码下失败，修好后通过。**

**这一条的意义不在 0.1 pp，而在方法论：**
**这一轮四次独立重算里，这是唯一一次"我的数和仓库的数不一致"，
而且方向是仓库错。**
**如果我当时认为"仓库的工具肯定是权威的"而直接采纳 +9.2，
这个缺陷就留到审稿人了。**
**所以"用仓库自己的工具重算"这条纪律是对的，
但它必须和"我自己另算一遍"配对使用——
前者保证实现和记录一致，后者保证实现本身是对的。**
