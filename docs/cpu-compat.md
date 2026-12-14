# ARM64 容器报 Failed to initialize cpuinfo

只针对 `uname -m` 为 `aarch64`、但 `/proc/cpuinfo` 显示 `GenuineIntel` 的异常容器。正常主机跳过本页。优先让平台修复挂载；更换镜像后重新检查。此问题与补丁能否应用、原生库是否匹配是三件不同的事。

若暂时不能更换容器，下面是实测方法的可移植版本：从当前内核读取 HWCAP 和各 CPU 的 MIDR，在独立工作目录生成描述文件，为当前 Bash 的子进程编译一个只重定向 `/proc/cpuinfo` 的兼容库。不修改系统文件。仅在可信、自己独占的目录操作。需要已完成[环境准备](installation.md#environment)，且没有其他 LD_PRELOAD。以下命令仅供这种异常容器使用，退出终端后不再生效。

```bash
cd "$WORK" && python - <<'PY'
import ctypes
import os
import platform
from pathlib import Path

if platform.machine() != "aarch64" or "GenuineIntel" not in Path("/proc/cpuinfo").read_text():
    raise SystemExit("Not the tested container issue")
if os.environ.get("LD_PRELOAD"):
    raise SystemExit("Use a clean shell without LD_PRELOAD")
libc = ctypes.CDLL(None)
libc.getauxval.restype = ctypes.c_ulong
caps = libc.getauxval(16)
if not caps or caps >> 32 or libc.getauxval(26):
    raise SystemExit("Unsupported HWCAP/HWCAP2; use a correctly configured image")
flags = ("fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid "
         "asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sve asimdfhm "
         "dit uscat ilrcpc flagm ssbs sb paca pacg").split()
features = " ".join(flag for bit, flag in enumerate(flags) if caps & (1 << bit))
rows = []
for cpu in sorted(os.sched_getaffinity(0)):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/regs/identification/midr_el1")
    midr = int(path.read_text(), 16)
    rows.append(f"processor\t: {cpu}\nFeatures\t: {features}\n"
                f"CPU implementer\t: 0x{midr >> 24:02x}\nCPU architecture: 8\n"
                f"CPU variant\t: 0x{(midr >> 20) & 15:x}\n"
                f"CPU part\t: 0x{(midr >> 4) & 4095:03x}\nCPU revision\t: {midr & 15}\n")
with Path("cpuinfo").open("x") as output:
    output.write("\n".join(rows) + "\n")
PY
```

仅在上一步成功后继续。以下命令从标准输入编译，不需要下载二进制文件。

```bash
gcc -shared -O2 -fPIC -x c - -ldl -o "$WORK/cpu-view.so" <<'C'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *cpu_path(const char *path) {
    const char *view = getenv("ASCEND_MOE_CPUINFO");
    return view && path && !strcmp(path, "/proc/cpuinfo") ? view : path;
}

#define WRAP_OPEN(name) \
int name(const char *path, int flags, ...) { \
    int (*next)(const char *, int, ...) = dlsym(RTLD_NEXT, #name); \
    if ((flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE) { \
        va_list args; \
        va_start(args, flags); \
        mode_t mode = va_arg(args, mode_t); \
        va_end(args); \
        return next(cpu_path(path), flags, mode); \
    } \
    return next(cpu_path(path), flags); \
}

#define WRAP_FOPEN(name) \
FILE *name(const char *path, const char *mode) { \
    FILE *(*next)(const char *, const char *) = dlsym(RTLD_NEXT, #name); \
    return next(cpu_path(path), mode); \
}

WRAP_OPEN(open)
WRAP_OPEN(open64)
WRAP_FOPEN(fopen)
WRAP_FOPEN(fopen64)
C
```

编译成功后，**只在这一台异常机器**的 `$WORK/env.sh` 末尾追加一次：

```bash
cat >> "$WORK/env.sh" <<'ENV'
test -s "$WORK/cpuinfo" && test -r "$WORK/cpu-view.so" || return 1
export ASCEND_MOE_CPUINFO="$WORK/cpuinfo"
export LD_PRELOAD="$WORK/cpu-view.so"
ENV
source "$WORK/env.sh" &&
python -c 'import torch; print(torch.linspace(0.25, 1.5, 3, dtype=torch.float16).float())'
```

预期 `tensor([0.2500, 0.8750, 1.5000])`。请同时保留 cpuinfo 和 cpu-view.so。更换主机后不能沿用生成文件；挂载修复后移除追加的三行，打开新终端再继续。
