"""Offline evidence report. Neither example executes a kernel."""
from kernelproof import Observation, check
from .demo import REFERENCE, KERNEL
from .cuda import CASES


def rms_capture():
    # Representative first elements recorded in evidence/cuda_epsilon.txt.
    # They are not new runs, and the two inputs are NOT repeat trials.
    ref, code = CASES['rms']
    return check(ref, code.replace('1e-5f', '1e-6f'), backend='cuda',
                 dtype='float32', atol=2e-5, rtol=2e-5, observations=[
                     Observation([2.999996424], [2.999999523], label='x=2'),
                     Observation([0.904534042], [2.121320248], label='x=0.001', stress=True),
                 ])


if __name__ == '__main__':
    print('Difference of squares: rounded pointwise model')
    print(check(REFERENCE, KERNEL).summary())
    print('\nRMSNorm epsilon mutation: two previously captured FP32 elements')
    print(rms_capture().summary())
