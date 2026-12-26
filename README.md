# Air3S LiveMap

本地 Python + OpenCV + NumPy 增量拼图:ORB 特征 → 与上一参考帧比值检验匹配 → 鲁棒仿射(RANSAC `estimateAffinePartial2D`)→ 累积变换写入带掩码的画布(只填充新区域)。最新帧在地图上以青色框高亮。

## 运行(NixOS)
```
nix-shell -p 'python3.withPackages (p: [ p.opencv4 p.numpy ])' ffmpeg
python3 test_smoke.py     # 烟雾测试:已知平移、覆盖增长、低纹理拒绝
python3 server.py         # 打开 http://127.0.0.1:18774
```
备选(通用 pip):
```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt     # 另需系统安装 ffmpeg(仅 RTMP 接入需要)
python3 test_smoke.py && python3 server.py
```

## 页面功能
- **合成航拍演示**:程序化生成的风格化航拍图,逐帧 GET 裁剪再逐帧 POST `/api/frame`,地图实时增长。
- **本地视频**:选文件 →「视频开始」,浏览器抽帧提交;上一帧处理完才排下一次采样。
- **暂停/重置**:中止在途请求;后端 `epoch` 拒绝重置前发出的过期帧(409)。
- **直播预览**:被动轮询状态,仅在帧数变化时刷新最新预览与地图(不回放、不堆积);用于查看 RTMP 接入的结果。

## Air 3S 图传接入(RTMP,尚未真机验证)
`rtmp_ingest.py`(仅标准库 + `ffmpeg` 可执行文件)让 ffmpeg 作为 RTMP 服务端监听,接收 DJI Fly 推流,**忽略音频**,按 `--fps`(默认 3)抽帧转 JPEG,只把**最新一帧** POST 到本机 `/api/frame`(处理慢时旧帧被丢弃,保证时效)。重置地图后遇 409 会自动刷新 epoch 并继续。

先开两个终端(同一 nix-shell):
```
python3 server.py
python3 rtmp_ingest.py                      # 默认只听 127.0.0.1:11935
python3 rtmp_ingest.py --rtmp-host 192.168.1.23   # 显式指定本机私网 IPv4(用于手机/遥控器推流)
```
推流地址:`rtmp://<电脑私网IP>:11935/live/air3s`(`--app`、`--key`、`--rtmp-port` 可改)。然后打开页面点「直播预览」。

选项:`--start-timeout`(默认 120 秒内无人推流则退出)、`--idle-timeout`(15 秒无帧退出)、`--max-seconds`、`--loop`(会话结束后重新监听)。Ctrl-C 会终止 ffmpeg 子进程。

### DJI Fly 设置(RC 2 / 手机)
在 DJI Fly 中:**图传 > 直播平台 > RTMP**,填入上面的推流地址。官方文档称 RTMP 为 720p;较新版本可能需要在遥控器上**插入麦克风**才能开播。具体以你的固件/App 版本为准。

### 网络要求(重要)
- 推流端(遥控器或手机)和运行本程序的电脑**必须网络互通**:同一可信局域网/热点,并且电脑能被它们访问到该私网 IP。
- 若电脑在外地,**不能**填普通内网 IP(如 192.168.x.x),那样无法互通。本项目**不会**自动开公网、端口转发或改系统网络/防火墙,也不建议这样做。
- 首次测试请在同一可信局域网内进行。
- **普通 RTMP 没有认证,也不加密**;URL 里的 key 只是路径,不是密码。因此程序拒绝 `0.0.0.0`、公网地址、IPv6、链路本地地址,只接受回环或显式给出的私网 IPv4;同时 LiveMap API 永远只走环回。若系统防火墙拦截该端口,需你自行在可信网络内放行,本项目不会代劳。

## RTMP 烟雾测试
```
python3 smoke_rtmp.py
```
用 `samples/pexels-farmland-4907896.mp4`,以 `-re` 实时速度经 ffmpeg 推到随机环回端口的 RTMP,运行同一 server + ingest,断言至少 5 帧被接收、覆盖像素增长,并回收所有子进程。缺少 ffmpeg 或样片时输出 SKIP(退出码 2)。

## 安全与输入校验
- `server.py` 仅绑定回环,默认端口 **18774**,非回环 `--host` 直接退出;校验 Host/Origin(防 DNS 重绑定)。
- `/api/frame`:需 Content-Length;正文 ≤ 4 MiB(413);JPEG 魔数(415);可解码(400);单边 32–4096 px(413)。

## 限制
仿射(相似变换)假设,适合近似俯视平面场景;无回环/全局优化,会有漂移;画布固定 4096²,走出边缘的帧被拒绝;低纹理帧被拒绝并计数。**真实 Air 3S/DJI Fly 推流、ffmpeg `-listen` 对 DJI 握手的兼容性均未验证。**
