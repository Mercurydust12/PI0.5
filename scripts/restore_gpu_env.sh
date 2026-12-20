#!/usr/bin/env bash
set -e

echo "=== [1/4] 检查显卡与加载环境变量 ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
source /mnt/workspace/pi05_repro/env.sh

echo "=== [2/4] 切换阿里云内网 apt 源并安装离屏渲染库 ==="
if ! ldconfig -p | grep -q "libEGL.so.1"; then
  sed -i 's|mirrors.aliyun.com|mirrors.cloud.aliyuncs.com|g' /etc/apt/sources.list
  apt-get update -qq && apt-get install -y -qq libegl1 libgles2 libgl1 libosmesa6
else
  echo "EGL 库已存在，跳过 apt 安装。"
fi

echo "=== [3/4] 恢复 lerobot 可编辑安装（走默认内网 PyPI 源）==="
if ! python -c "import lerobot, libero" 2>/dev/null; then
  cd /mnt/workspace/pi05_repro/lerobot
  pip install -e ".[pi,libero]"
else
  echo "lerobot 与 libero 已安装，跳过 pip。"
fi

echo "=== [4/4] 恢复 LIBERO 配置与持久化 3D 资产软链接 ==="
CACHE_ASSETS="/mnt/workspace/pi05_repro/cache/libero_assets"
CACHE_CFG="/mnt/workspace/pi05_repro/cache/libero_config/config.yaml"

if [ -f "$CACHE_CFG" ]; then
  mkdir -p /root/.libero
  cp "$CACHE_CFG" /root/.libero/config.yaml
fi

LIBERO_ASSETS_DST=$(python -c "import libero, os; print(os.path.join(list(libero.__path__)[0], 'libero', 'assets'))")
if [ -d "$CACHE_ASSETS" ]; then
  rm -rf "$LIBERO_ASSETS_DST"
  ln -s "$CACHE_ASSETS" "$LIBERO_ASSETS_DST"
  echo "已挂接软链接: $LIBERO_ASSETS_DST -> $CACHE_ASSETS"
else
  echo "[警告] 未找到缓存资产目录 $CACHE_ASSETS"
fi

echo "=== 环境校验 ==="
python -c "
import torch, lerobot, bitsandbytes, peft
print(f'Torch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | lerobot: {lerobot.__version__} | bnb: {bitsandbytes.__version__} | peft: {peft.__version__}')
"
ls -lh /mnt/workspace/pi05_repro/outputs/stage1_ablation/stage1_summary.*
