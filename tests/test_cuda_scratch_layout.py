#!/usr/bin/env python3
"""Host-side check that CUDA per-layer scratch allocations cover every buffer carved from them."""
import os, re, subprocess, sys, tempfile

src = open(sys.argv[1] if len(sys.argv) > 1 else "src/wubu_gpu_kernels.cu").read()
a = src.index("typedef struct {\n    float *xn_a")
b = src.index("\n}\n", src.index("static void wubu_delta_layer_ptrs")) + 3
body = src[a:b]
# Expose how far each cursor advanced.
body = re.sub(r"(static void wubu_(?:attn|delta)_layer_ptrs.*?)(\n\})",
              r"\1\n    used_f = f - f0; used_d = d - d0;\2", body, flags=re.S)
body = re.sub(r"(float \*f = [^;]*;)", r"\1 float *f0 = f;", body)
body = re.sub(r"(double \*d = [^;]*;)", r"\1 double *d0 = d;", body)
prog = """#include <stddef.h>
#include <stdio.h>
typedef struct { size_t T, S, D, H, attn_max_slots, attn_nnest, delta_R, delta_DR;
  float *d_attn_scr, *d_delta_scr; double *d_attn_dbl, *d_delta_dbl; } WuBuGpuTrainer;
static size_t used_f, used_d;
static float fb[1]; static double db[1];
""" + body + """
#define CHK(n, u, h) do { size_t U = (u), A = (h); if (U != A) { \
  printf("%s: layout uses %zu, allocation holds %zu\\n", n, U, A); bad++; } } while (0)
int main(void) {
  int bad = 0; size_t cfg[][6] = {{128,128,16,16,4,8},{64,32,4,8,0,4},{256,96,6,32,3,16},
                                 {128,128,16,17,112,8}};
  for (int i = 0; i < 4; i++) {
    WuBuGpuTrainer t = {cfg[i][0], 4u*cfg[i][0], cfg[i][1],cfg[i][2],cfg[i][3],
                        cfg[i][4],cfg[i][5], cfg[i][2]*cfg[i][5], fb, fb, db, db};
    WuBuAttnLayerDev ap; WuBuDeltaLayerDev dp;
    wubu_attn_layer_ptrs(&t, 0, &ap);
    CHK("attn floats", used_f, wubu_attn_layer_floats(t.S,t.D,t.H,t.attn_max_slots));
    CHK("attn doubles", used_d, wubu_attn_layer_doubles(t.S,t.D,t.attn_nnest,t.H));
    wubu_delta_layer_ptrs(&t, 0, &dp);
    CHK("delta floats", used_f, wubu_delta_layer_floats(t.S,t.delta_DR,t.H,t.delta_R));
    CHK("delta doubles", used_d, 2u*t.H);
  }
  if (!bad) puts("cuda scratch layout OK");
  return bad != 0;
}
"""
with tempfile.TemporaryDirectory() as w:
    c, x = os.path.join(w, "l.c"), os.path.join(w, "l")
    open(c, "w").write(prog)
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O0", c, "-o", x], check=True)
    sys.exit(subprocess.run([x]).returncode)
