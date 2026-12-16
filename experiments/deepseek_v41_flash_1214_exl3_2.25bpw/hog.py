# Stand-in for a 32 GB VM: 33 GiB of locked RAM. First in line for the OOM killer.
import ctypes,mmap,time,sys
open("/proc/self/oom_score_adj","w").write("1000")
n=33*2**30; m=mmap.mmap(-1,n); l=ctypes.CDLL(None,use_errno=True)
a=ctypes.addressof(ctypes.c_char.from_buffer(m))
if l.mlock(ctypes.c_void_p(a),ctypes.c_size_t(n)): sys.exit("mlock failed %d"%ctypes.get_errno())
print("locked",flush=True); time.sleep(float(sys.argv[1]))
