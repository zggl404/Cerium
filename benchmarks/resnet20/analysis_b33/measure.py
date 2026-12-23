"""Native single-GPU ResNet20, launched from benchmarks/resnet20."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

def data(path):
    raw = Path(path).read_bytes()
    batch = np.frombuffer(raw, np.uint8).reshape(10000, 3073)[:100]
    vals = batch[:,1:].astype(np.float32).reshape(-1,3,32,32) / 255
    vals -= np.array([.4914,.4822,.4465], np.float32)[None,:,None,None]
    vals /= np.array([.2023,.1994,.2010], np.float32)[None,:,None,None]
    original = np.loadtxt('testFile/test_values_25.txt', dtype=np.float32).reshape(25,3,32,32)
    error = float(np.max(np.abs(original-vals[:25])))
    if error > 5e-7 or not np.array_equal(batch[:25,0], np.loadtxt('testFile/test_label.txt')):
        raise ValueError('CIFAR-10 input mismatch')
    print('CIFAR',hashlib.sha256(raw).hexdigest(),'first25_max_diff',error,flush=True)
    vals[:25] = original
    return vals, batch[:,0]


def main():
    sys.path.insert(0, str(Path.cwd()))
    import resnet_runner as r
    from cerium import runtime as rt
    mode, source, out = sys.argv[1:4]
    profile = mode == 'trace'
    assert mode in ('trace','accuracy','probe')
    nvtx = ct.CDLL('libnvToolsExt.so.1') if profile else None
    count = {'accuracy':100, 'trace':int(os.getenv("TRACE_COUNT",6)), 'probe':1}[mode]
    images, labels = r.load_dataset('.') if source == 'bundled' else data(source)
    if len(labels) < count:
        raise ValueError(f'Need {count} images, found {len(labels)}')
    lib = ct.CDLL('libcudart.so')
    def cuda(name):
        status = getattr(lib, name)()
        if status:
            raise RuntimeError(f'{name} failed with {status}')
    raw = r.get_resnet_raw_inputs()
    raw.update(r.get_bootstrap_runner_inputs('b33',19))
    raw['image'] = ([0]*r.SLOTS,1<<20)
    context = rt.Context(r.SLOTS, r.Primes)
    sk = r.generate_secret_key(r.SLOTS,32768)
    epk = r.generate_secret_key(r.SLOTS,32)
    seed = np.random.randint(0,2**32-1,size=8).tolist()
    ec = rt.CKKSEncryptorContext(context,sk,epk,seed)
    enc = rt.CKKSEncryptor(ec,seed)
    io = rt.IOGenerator(context)
    base = os.environ.get('CERIUM_PROFILE_COMPILED', 'outputs/compiled')
    name = 'main_1gpus'
    raw_in = rt.RawInputsWrapper(raw)
    raw.clear()
    if '--reuse' not in sys.argv:
        for fn in ('bootstrap_32K_33_1gpus','relu',name):
            print('Generating',fn,flush=True)
            r.generate_inputs(r.CeriumFunctionSetup(context,ec,base,fn,raw_in,1,4096,True,True,False))
    print('Loading graph',flush=True)
    program = rt.FusedKernelProgram(context,base,name)
    functions = program.make_program(1,{name:{'use_cudagraph':'True'}},raw_in)
    fn = functions[name]
    del raw_in
    print('Ready',flush=True)
    with open(out, 'x') as log:
        for i in range(count):
            image, label = r.load_image(i,images.ravel(),labels)
            wrapper = rt.RawInputsWrapper(image)
            encrypted = io.generate_ciphertext_inputs(f'{base}/{name}/program_inputs',wrapper,ec)
            fn.copy_ciphertext_inputs_to_gpu(f'{base}/{name}/inputs',1,encrypted)
            cuda('cudaDeviceSynchronize')
            if profile and i == 1:
                cuda('cudaProfilerStart')
            if profile and i:
                nvtx.nvtxRangePushA(f'b33-image-{i}'.encode())
            t = time.perf_counter_ns()
            program.run()
            cuda('cudaDeviceSynchronize')
            elapsed = (time.perf_counter_ns()-t)*1e-6
            if profile and i:
                nvtx.nvtxRangePop()
            if profile and i == count-1:
                cuda('cudaProfilerStop')
            outputs = fn.get_program_outputs()
            decoded = enc.decrypt_and_decode(outputs['result'], r.ImgScale)
            logits = np.asarray(decoded)[:10]
            if not np.isfinite(logits).all():
                raise ValueError(f'image {i} not finite')
            row = dict(image=i, label=int(label), pred=r.get_prediction({'result':decoded}),
                       ms=elapsed, logits=logits.real.tolist(), imag=float(abs(logits.imag).max()))
            print(json.dumps(row), file=log, flush=True)
            print('Image',i,'label',label,'pred',row['pred'],'ms',round(elapsed,3),flush=True)

if __name__ == '__main__':
    main()
