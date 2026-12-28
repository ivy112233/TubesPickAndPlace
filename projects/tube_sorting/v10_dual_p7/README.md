# V10.2 P7 抓取微调停稳复核

独立安装 `v10_dual_p7/`。保留 P6 末端复拍、六份权重、抓放路径、原位按压和原有联锁。P7 还没有实机抓取验证。

## 工位启动

21:29 的 AD4 → BF4 订单在空爪微调后请求保持，记录不能证明当前已回到起点。请由现场操作员按工位规程接管，确认已恢复到允许的空爪起点，夹爪、管架和相机正常，运动范围无人，急停可用。不要在上次保持位置直接启动，不要同时打开两个工位窗口。此前 21:28:02 的启动路径净空不足，相关联锁保留。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 -B -m v10_dual_p7.gui --station
```

1. 确认窗口显示 V10.2 P7，前往观察位 3，重新获取双架图。
2. 按现场情况选择源管与目标空孔。仅当 AD4 有管、BF4 为空且邻管净空合适时沿用 AD4 → BF4。检查路径，首轮只点「抓取并持管回程」。
3. 观察「空爪微调已到位」及「微调停稳复核通过」提示，随后应获取新的第二张 K0。下一条抓取 K1 才表示进入下一阶段。在高位再次中止时按现场规程接管，不强制下探。
4. 原有点位确认、两次低位匹配、末段原位复拍正常工作。触发末段复拍时，两组新双相机图的左右指必须全部匹配同一份旧持管参考，并且两组各自通过原高度和模型 Z，末次停稳、位置与空爪力基线联锁通过才会自动闭爪。没有人工放行通道。10 和 5.1 mm 是控制开度。
5. 分别核对实际闭爪请求、接触、提离和持管回到观察位 3。持管时不要重新启动空爪流程。确认管号和持管稳定后再单独验证放置，原高位与浅插前检查仍有效。按压沿用原地上撤、闭指、竖直按压。

## 本次处理

只调整直腕空爪抓取第一次 K0 微调后、第二次 K0 取景前的顺序。原到位检查通过后，使用工位驱动 `wait_for_tcp_still` 的完整新反馈窗口，再对同一条末端指令执行只读到位复核。两侧取景静止检查保留。等待期间不重发关节指令，不补拍旧图，不放宽 0.15 mm 静止条件。静止检查失败仍中止并按原流程请求保持。

## 查看证据

`output/ppo/v10_dual_p7/<时间>_v10_gui/<订单>_pick/` 中的 `live.jsonl` 保存 `pick_trim_arrival`、`pick_trim_ready`、`p0_response`、`rgb`、`v10_rgb`。两条微调记录含初次到位与复核后的关节、法兰和时间。拍照前后静止比较失败时 `stationary_stop` 记录触发检查的两份反馈。已存图但未形成决策的帧不纳入策略回放。

若触发末段复拍，检查 `pick_still_start`、两条 `pick_still_frame` 和 `pick_still_result`。用 `io.json` 的 `jaw_requests`、`grip_attempted`、`contact_confirmed`、`lift_confirmed`、`loaded_obs3` 区分各阶段。未执行的阶段不计失败。

仅回放 21:29 存档，预期只有一个有效抓取决策和一个未采纳的图像对。

```bash
cd /home/danny/TubesPickAndPlace/projects/tube_sorting
../../scripts/python.sh V4 -B -m v10_dual_p7 replay --record output/ppo/v10_dual_p6/20261227_212840_223224_v10_gui/20261227_212911_386218_AD4_BF4_pick
```

校验程序与界面文件。

```bash
(cd v10_dual_p7 && sha256sum --quiet -c SHA256SUMS && cd gui && sha256sum --quiet -c SHA256SUMS)
```
