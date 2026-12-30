from std.algorithm import vectorize
from max.algorithm import parallelize
from std.collections import Array
from std.math import sqrt, exp, tanh, cosh, log
from std.memory import (
    Pointer,
    unsafe_memset_zero,
    unsafe_memcpy,
)
from std.memory.alloc import unsafe_alloc
from std.os.path import exists, getsize
from std.sys import CompilationTarget
from std.sys.info import simd_width_of, size_of
from std.time import perf_counter_ns


def get_simd_width() -> Int:
    if CompilationTarget.is_apple_silicon():
        return 4 * simd_width_of[dtype]()
    else:
        return 2 * simd_width_of[dtype]()


comptime dtype = DType.float32  # must be float32 for now
comptime dtype_int = DType.int32  # must be int32 for now

comptime SIZEOF_FLOAT = size_of[dtype]()
comptime SIZEOF_INT = size_of[dtype_int]()
comptime SIZEOF_UINT16 = size_of[DType.uint16]()

comptime SIMD_WIDTH = get_simd_width()

comptime RU32_HEX = 0x2545F4914F6CDD1D
comptime RF32_DIV = 16777216.0


comptime FLOAT = SIMD[dtype, 1]
comptime INT = SIMD[dtype_int, 1]

comptime FloatPtr = Pointer[Scalar[dtype], MutUntrackedOrigin]
comptime IntPtr = Pointer[Scalar[dtype_int], MutUntrackedOrigin]

comptime M_PI: FLOAT = 3.141592653589793115997963468544185161590576171875

comptime NUM_PARALLELIZE = 8
comptime UNROLL_FACTOR = 4


## ----------------------------------------------------------------------------
# all the individual layers' forward and backward passes


def encoder_forward(
    vout: FloatPtr,
    inp: IntPtr,
    wte: FloatPtr,
    wpe: FloatPtr,
    B: Int,
    T: Int,
    C: Int,
):
    def _calc(b: Int) {imm}:
        for t in range(T):
            # seek to the output position in out[b,t,:]
            var out_bt: FloatPtr = vout.unsafe_offset(b * T * C).unsafe_offset(t * C)
            # get the index of the token at inp[b, t]
            var ix = inp[unsafe_offset=b * T + t]
            # seek to the position in wte corresponding to the token
            var wte_ix: FloatPtr = wte.unsafe_offset(Int(ix) * C)
            # seek to the position in wpe corresponding to the position
            var wpe_t: FloatPtr = wpe.unsafe_offset(t * C)
            # add the two vectors and store the result in out[b,t,:]

            def _op[width: Int](iv: Int) {out_bt, wte_ix, wpe_t}:
                out_bt.unsafe_store(
                    iv,
                    wte_ix.unsafe_load[width=width](iv)
                    + wpe_t.unsafe_load[width=width](iv),
                )

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op)

    parallelize(_calc, B)


def encoder_backward(
    dwte: FloatPtr,
    dwpe: FloatPtr,
    dout: FloatPtr,
    inp: IntPtr,
    B: Int,
    T: Int,
    C: Int,
):
    def _calc(b: Int) {imm}:
        for t in range(T):
            var dout_bt: FloatPtr = dout.unsafe_offset(b * T * C).unsafe_offset(t * C)
            var ix = inp[unsafe_offset=b * T + t]
            var dwte_ix: FloatPtr = dwte.unsafe_offset(Int(ix) * C)
            var dwpe_t: FloatPtr = dwpe.unsafe_offset(t * C)

            def _op[width: Int](iv: Int) {dout_bt, dwte_ix, dwpe_t}:
                var d = dout_bt.unsafe_load[width=width](iv)
                dwte_ix.unsafe_store(
                    iv, dwte_ix.unsafe_load[width=width](iv) + d
                )
                dwpe_t.unsafe_store(iv, dwpe_t.unsafe_load[width=width](iv) + d)

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op)

    # serial over b: every b accumulates into the same dwte and dwpe
    for b in range(B):
        _calc(b)


def layernorm_forward(
    vout: FloatPtr,
    mean: FloatPtr,
    rstd: FloatPtr,
    inp: FloatPtr,
    weight: FloatPtr,
    bias: FloatPtr,
    B: Int,
    T: Int,
    C: Int,
):
    var eps: FLOAT = 1e-5

    def _calc(b: Int) {imm}:
        for t in range(T):
            # seek to the input position inp[b,t,:]
            var x: FloatPtr = inp.unsafe_offset(b * T * C).unsafe_offset(t * C)
            # calculate the mean
            var m: FLOAT = 0.0

            def _op[width: Int](iv: Int) {x, mut m}:
                m += x.unsafe_load[width=width](iv).reduce_add[1]()

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op)

            m = m / FLOAT(C)

            # calculate the variance (without any bias correction)
            var v: FLOAT = 0.0

            def _op2[width: Int](iv: Int) {x, m, mut v}:
                var xshift = x.unsafe_load[width=width](iv) - m
                v += pow(xshift, 2).reduce_add[1]()

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op2)

            v = v / FLOAT(C)

            # calculate the rstd
            var s: FLOAT = FLOAT(1.0) / sqrt(v + eps)

            # seek to the output position in out[b,t,:]
            var out_bt: FloatPtr = vout.unsafe_offset(b * T * C).unsafe_offset(t * C)

            def _op3[width: Int](iv: Int) {s, x, m, weight, bias, out_bt}:
                var n = s * (
                    x.unsafe_load[width=width](iv) - m
                )  # normalized output
                out_bt.unsafe_store(
                    iv,
                    n * weight.unsafe_load[width=width](iv)
                    + bias.unsafe_load[width=width](iv),
                )  # scale and shift it

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op3)

            # cache the mean and rstd for the backward pass later
            mean[unsafe_offset=b * T + t] = m
            rstd[unsafe_offset=b * T + t] = s

    parallelize(_calc, B)


def layernorm_backward(
    dinp: FloatPtr,
    dweight: FloatPtr,
    dbias: FloatPtr,
    dout: FloatPtr,
    inp: FloatPtr,
    weight: FloatPtr,
    mean: FloatPtr,
    rstd: FloatPtr,
    B: Int,
    T: Int,
    C: Int,
):
    def _calc(b: Int) {imm}:
        for t in range(T):
            var dout_bt: FloatPtr = dout.unsafe_offset(b * T * C).unsafe_offset(t * C)
            var inp_bt: FloatPtr = inp.unsafe_offset(b * T * C).unsafe_offset(t * C)
            var dinp_bt: FloatPtr = dinp.unsafe_offset(b * T * C).unsafe_offset(t * C)
            var mean_bt: FLOAT = mean[unsafe_offset=b * T + t]
            var rstd_bt: FLOAT = rstd[unsafe_offset=b * T + t]

            # first: two reduce operations
            var dnorm_mean: FLOAT = 0.0
            var dnorm_norm_mean: FLOAT = 0.0

            def _op[
                width: Int
            ](iv: Int) {
                inp_bt,
                mean_bt,
                rstd_bt,
                weight,
                dout_bt,
                mut dnorm_mean,
                mut dnorm_norm_mean,
            }:
                var norm_bti = (
                    inp_bt.unsafe_load[width=width](iv) - mean_bt
                ) * rstd_bt
                var dnorm_i = weight.unsafe_load[width=width](
                    iv
                ) * dout_bt.unsafe_load[width=width](iv)
                dnorm_mean += dnorm_i.reduce_add[1]()
                dnorm_norm_mean += (dnorm_i * norm_bti).reduce_add[1]()

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op)

            dnorm_mean = dnorm_mean / FLOAT(C)
            dnorm_norm_mean = dnorm_norm_mean / FLOAT(C)

            # now iterate again and accumulate all the gradients

            def _op2[
                width: Int
            ](iv: Int) {
                inp_bt,
                mean_bt,
                rstd_bt,
                weight,
                dout_bt,
                dbias,
                dweight,
                dinp_bt,
                dnorm_mean,
                dnorm_norm_mean,
            }:
                var norm_bti = (
                    inp_bt.unsafe_load[width=width](iv) - mean_bt
                ) * rstd_bt
                var dnorm_i = weight.unsafe_load[width=width](
                    iv
                ) * dout_bt.unsafe_load[width=width](iv)
                # gradient contribution to bias
                dbias.unsafe_store(
                    iv,
                    dbias.unsafe_load[width=width](iv)
                    + dout_bt.unsafe_load[width=width](iv),
                )
                # gradient contribution to weight
                dweight.unsafe_store(
                    iv,
                    dweight.unsafe_load[width=width](iv)
                    + norm_bti * dout_bt.unsafe_load[width=width](iv),
                )
                # gradient contribution to input
                dinp_bt.unsafe_store(
                    iv,
                    dinp_bt.unsafe_load[width=width](iv)
                    + (dnorm_i - dnorm_mean - (norm_bti * dnorm_norm_mean))
                    * rstd_bt,
                )

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op2)

    # serial over b: every b accumulates into the same dweight and dbias
    for b in range(B):
        _calc(b)


def matmul_forward_naive(
    vout: FloatPtr,
    inp: FloatPtr,
    weight: FloatPtr,
    bias: Optional[FloatPtr],
    B: Int,
    T: Int,
    C: Int,
    OC: Int,
):
    # the most naive implementation of matrix multiplication
    # this serves as an algorithmic reference, and as a fallback for
    # unfriendly input shapes inside matmul_forward(), below.
    # pragma omp parallel for collapse(2)

    def _calc(bt: Int) {imm}:
        var b = bt // T
        var t = bt % T
        var out_bt: FloatPtr = vout.unsafe_offset(b * T * OC).unsafe_offset(t * OC)
        var inp_bt: FloatPtr = inp.unsafe_offset(b * T * C).unsafe_offset(t * C)

        for o in range(OC):
            var val: FLOAT = 0.0
            if bias:
                val = bias.value()[unsafe_offset=o]
            var wrow: FloatPtr = weight.unsafe_offset(o * C)

            def _op[width: Int](iv: Int) {inp_bt, wrow, mut val}:
                var t = inp_bt.unsafe_load[width=width](
                    iv
                ) * wrow.unsafe_load[width=width](iv)
                val += t.reduce_add[1]()

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op)

            out_bt[unsafe_offset=o] = val

    parallelize(_calc, B * T)


def matmul_forward(
    vout: FloatPtr,
    inp: FloatPtr,
    weight: FloatPtr,
    bias: Optional[FloatPtr],
    B: Int,
    T: Int,
    C: Int,
    OC: Int,
):
    # most of the running time is spent here and in matmul_backward
    # therefore, the implementation below is very mildly optimized
    # this function is otherwise identical to that of matmul_forward_naive()
    # OC is short for "output channels"
    # inp is (B,T,C), weight is (OC, C), bias is (OC)
    # out will be (B,T,OC)

    # make sure the tiled loop will be correct or fallback to naive version
    comptime LOOP_UNROLL = 8
    if B * T % LOOP_UNROLL != 0:
        matmul_forward_naive(vout, inp, weight, bias, B, T, C, OC)
        return

    # collapse the B and T loops into one and turn it into a strided loop.
    # then we can tile the inner loop, and reuse the loaded weight LOOP_UNROLL many times
    # pragma omp parallel for

    # width of the partial sums: one vector register each (4 floats on Apple silicon,
    # 8 with AVX2, 16 with AVX-512), so the LOOP_UNROLL sums fit in the registers
    comptime SUM_WIDTH = simd_width_of[dtype]()

    def _calc(obt_tile: Int) {imm}:
        var obt = obt_tile * LOOP_UNROLL
        for o in range(OC):
            var wrow: FloatPtr = weight.unsafe_offset(o * C)
            # we'll keep LOOP_UNROLL many results in registers,
            # each as SUM_WIDTH-wide partial sums
            var result = Array[SIMD[dtype, SUM_WIDTH], LOOP_UNROLL](
                fill=SIMD[dtype, SUM_WIDTH](0)
            )
            # inner loops. Because we do LOOP_UNROLL steps of inner bt, we can cache
            # the value of weight[i + o * C] and reuse it.
            var i = 0
            while i + SUM_WIDTH <= C:
                var w = wrow.unsafe_load[width=SUM_WIDTH](i)
                # unrolled at compile time, so each result[ibt] can stay in a register
                comptime for ibt in range(LOOP_UNROLL):
                    var bt = obt + ibt
                    result[ibt] += inp.unsafe_load[width=SUM_WIDTH](bt * C + i) * w
                i += SUM_WIDTH
            # write back results to main memory, with the bias (if it exists)
            # and the elements left over at the end of the row
            for ibt in range(LOOP_UNROLL):
                var bt = obt + ibt
                var val: FLOAT = 0.0
                if bias:
                    val = bias.value()[unsafe_offset=o]
                val += result[ibt].reduce_add()
                for j in range(i, C):
                    val += inp[unsafe_offset=bt * C + j] * wrow[unsafe_offset=j]
                vout[unsafe_offset=bt * OC + o] = val

    parallelize(_calc, B * T // LOOP_UNROLL)


def matmul_backward(
    dinp: FloatPtr,
    dweight: FloatPtr,
    dbias: Optional[FloatPtr],
    dout: FloatPtr,
    inp: FloatPtr,
    weight: FloatPtr,
    B: Int,
    T: Int,
    C: Int,
    OC: Int,
):
    # most of the running time is spent here and in matmul_forward
    # this backward could be done in a single "round" of loops
    # but that doesn't afford an efficient parallelization strategy

    # backward into inp first, parallelize over B,T
    # pragma omp parallel for collapse(2)

    def _calc(bt: Int) {imm}:
        var b = bt // T
        var t = bt % T
        var dout_bt: FloatPtr = dout.unsafe_offset(b * T * OC).unsafe_offset(t * OC)
        var dinp_bt: FloatPtr = dinp.unsafe_offset(b * T * C).unsafe_offset(t * C)
        for o in range(OC):
            var wrow: FloatPtr = weight.unsafe_offset(o * C)
            var d: FLOAT = dout_bt[unsafe_offset=o]

            def _op[width: Int](iv: Int) {dinp_bt, wrow, d}:
                dinp_bt.unsafe_store(
                    iv,
                    dinp_bt.unsafe_load[width=width](iv)
                    + wrow.unsafe_load[width=width](iv) * d,
                )  # scale and shift it

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op)

    parallelize(_calc, B * T)
    # backward into weight/bias, parallelize over output channels OC
    # pragma omp parallel for

    def _calc2(o: Int) {imm}:
        for b in range(B):
            for t in range(T):
                var dout_bt: FloatPtr = dout.unsafe_offset(b * T * OC).unsafe_offset(t * OC)
                var inp_bt: FloatPtr = inp.unsafe_offset(b * T * C).unsafe_offset(t * C)
                var dwrow: FloatPtr = dweight.unsafe_offset(o * C)
                var d: FLOAT = dout_bt[unsafe_offset=o]
                if dbias:
                    dbias.value()[unsafe_offset=o] += d

                def _op[width: Int](iv: Int) {dwrow, inp_bt, d}:
                    dwrow.unsafe_store(
                        iv,
                        dwrow.unsafe_load[width=width](iv)
                        + inp_bt.unsafe_load[width=width](iv) * d,
                    )  # scale and shift it

                vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](C, _op)

    parallelize(_calc2, OC)


def attention_forward(
    vout: FloatPtr,
    preatt: FloatPtr,
    att: FloatPtr,
    inp: FloatPtr,
    B: Int,
    T: Int,
    C: Int,
    NH: Int,
):
    # input is (B, T, 3C) Q,K,V
    # preatt, att are (B, NH, T, T)
    # output is (B, T, C)
    var C3: Int = C * 3
    var hs: Int = C // NH  # head size
    var scale: FLOAT = FLOAT(1.0) / sqrt(FLOAT(hs))

    # pragma omp parallel for collapse(3)
    def _calc(b: Int) {imm}:
        # for b in range(B):
        for t in range(T):
            for h in range(NH):
                var query_t: FloatPtr = inp.unsafe_offset(b * T * C3).unsafe_offset(t * C3).unsafe_offset(h * hs)
                var preatt_bth: FloatPtr = (
                    preatt.unsafe_offset(b * NH * T * T).unsafe_offset(h * T * T).unsafe_offset(t * T)
                )
                var att_bth: FloatPtr = att.unsafe_offset(b * NH * T * T).unsafe_offset(h * T * T).unsafe_offset(t * T)

                # pass 1: calculate query dot key and maxval
                var maxval: FLOAT = FLOAT.min_finite

                for t2 in range(t + 1):
                    var key_t2: FloatPtr = (
                        inp.unsafe_offset(b * T * C3).unsafe_offset(t2 * C3).unsafe_offset(h * hs).unsafe_offset(C)
                    )  # +C because it's key

                    # (query_t) dot (key_t2)
                    var val: FLOAT = 0.0

                    def _op[width: Int](iv: Int) {query_t, key_t2, mut val}:
                        var t = query_t.unsafe_load[width=width](
                            iv
                        ) * key_t2.unsafe_load[width=width](iv)
                        val += t.reduce_add[1]()

                    vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](hs, _op)

                    val *= scale
                    if val > maxval:
                        maxval = val

                    preatt_bth[unsafe_offset=t2] = val

                # pass 2: calculate the exp and keep track of sum
                var expsum: FLOAT = 0.0

                def _op2[
                    width: Int
                ](iv: Int) {preatt_bth, maxval, att_bth, mut expsum}:
                    var expv = exp(
                        preatt_bth.unsafe_load[width=width](iv) - maxval
                    )
                    expsum += expv.reduce_add[1]()
                    att_bth.unsafe_store(iv, expv)

                vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](t + 1, _op2)

                var expsum_inv: FLOAT = 0.0
                if expsum != 0.0:
                    expsum_inv = FLOAT(1.0) / expsum

                # pass 3: normalize to get the softmax

                def _op3[width: Int](t2: Int) {att_bth, expsum_inv}:
                    att_bth.unsafe_store(
                        t2, att_bth.unsafe_load[width=width](t2) * expsum_inv
                    )

                vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](t + 1, _op3)
                unsafe_memset_zero(att_bth.unsafe_offset(t).unsafe_offset(1), T - t - 1)

                # pass 4: accumulate weighted values into the output of attention
                var out_bth: FloatPtr = vout.unsafe_offset(b * T * C).unsafe_offset(t * C).unsafe_offset(h * hs)
                # for i in range(hs):
                #    out_bth[i] = 0.0
                unsafe_memset_zero(out_bth, hs)

                for t2 in range(t + 1):
                    var value_t2 = (
                        inp.unsafe_offset(b * T * C3).unsafe_offset(t2 * C3).unsafe_offset(h * hs).unsafe_offset(C * 2)
                    )  # +C*2 because it's value
                    var att_btht2: FLOAT = att_bth[unsafe_offset=t2]

                    def _op4[
                        width: Int
                    ](iv: Int) {out_bth, att_btht2, value_t2}:
                        out_bth.unsafe_store(
                            iv,
                            out_bth.unsafe_load[width=width](iv)
                            + att_btht2 * value_t2.unsafe_load[width=width](iv),
                        )

                    vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](hs, _op4)

    parallelize(_calc, B)


def attention_backward(
    dinp: FloatPtr,
    dpreatt: FloatPtr,
    datt: FloatPtr,
    dout: FloatPtr,
    inp: FloatPtr,
    att: FloatPtr,
    B: Int,
    T: Int,
    C: Int,
    NH: Int,
):
    # inp/dinp are (B, T, 3C) Q,K,V
    # att/datt/dpreatt are (B, NH, T, T)
    # dout is (B, T, C)
    var C3: Int = C * 3
    var hs: Int = C // NH  # head size
    var scale: FLOAT = FLOAT(1.0) / sqrt(FLOAT(hs))

    def _calc(b: Int) {imm}:
        for t in range(T):
            for h in range(NH):
                var att_bth: FloatPtr = att.unsafe_offset(b * NH * T * T).unsafe_offset(h * T * T).unsafe_offset(t * T)
                var datt_bth: FloatPtr = (
                    datt.unsafe_offset(b * NH * T * T).unsafe_offset(h * T * T).unsafe_offset(t * T)
                )
                var dpreatt_bth: FloatPtr = (
                    dpreatt.unsafe_offset(b * NH * T * T).unsafe_offset(h * T * T).unsafe_offset(t * T)
                )
                var dquery_t: FloatPtr = dinp.unsafe_offset(b * T * C3).unsafe_offset(t * C3).unsafe_offset(h * hs)
                var query_t: FloatPtr = inp.unsafe_offset(b * T * C3).unsafe_offset(t * C3).unsafe_offset(h * hs)

                # backward pass 4, through the value accumulation
                var dout_bth: FloatPtr = dout.unsafe_offset(b * T * C).unsafe_offset(t * C).unsafe_offset(h * hs)
                for t2 in range(t + 1):
                    var value_t2: FloatPtr = (
                        inp.unsafe_offset(b * T * C3).unsafe_offset(t2 * C3).unsafe_offset(h * hs).unsafe_offset(C * 2)
                    )  # +C*2 because it's value
                    var dvalue_t2: FloatPtr = (
                        dinp.unsafe_offset(b * T * C3).unsafe_offset(t2 * C3).unsafe_offset(h * hs).unsafe_offset(C * 2)
                    )

                    def _op[
                        width: Int
                    ](iv: Int) {
                        datt_bth, value_t2, dout_bth, dvalue_t2, att_bth, t2
                    }:
                        # for i in range(hs):
                        # in the forward pass this was:
                        # out_bth[i] += att_bth[t2] * value_t2[i]
                        # so now we have:
                        datt_bth[unsafe_offset=t2] += (
                            value_t2.unsafe_load[width=width](iv)
                            * dout_bth.unsafe_load[width=width](iv)
                        ).reduce_add[1]()
                        dvalue_t2.unsafe_store(
                            iv,
                            dvalue_t2.unsafe_load[width=width](iv)
                            + att_bth[unsafe_offset=t2]
                            * dout_bth.unsafe_load[width=width](iv),
                        )

                    vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](hs, _op)

                # backward pass 2 & 3, the softmax
                # note that softmax (like e.g. tanh) doesn't need the input (preatt) to backward
                for t2 in range(t + 1):

                    def _op3[
                        width: Int
                    ](t3: Int) {att_bth, t2, dpreatt_bth, datt_bth}:
                        var local_derivative = -att_bth[
                            unsafe_offset=t2
                        ] * att_bth.unsafe_load[width=width](t3)
                        dpreatt_bth.unsafe_store(
                            t3,
                            dpreatt_bth.unsafe_load[width=width](t3)
                            + local_derivative * datt_bth[unsafe_offset=t2],
                        )

                    vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](
                        t + 1, _op3
                    )
                    dpreatt_bth[unsafe_offset=t2] += att_bth[unsafe_offset=t2] * datt_bth[unsafe_offset=t2]

                # backward pass 1, the query @ key matmul
                for t2 in range(t + 1):
                    var key_t2: FloatPtr = (
                        inp.unsafe_offset(b * T * C3).unsafe_offset(t2 * C3).unsafe_offset(h * hs).unsafe_offset(C)
                    )  # +C because it's key
                    var dkey_t2: FloatPtr = (
                        dinp.unsafe_offset(b * T * C3).unsafe_offset(t2 * C3).unsafe_offset(h * hs).unsafe_offset(C)
                    )  # +C because it's key

                    def _op2[
                        width: Int
                    ](iv: Int) {
                        dquery_t,
                        key_t2,
                        dpreatt_bth,
                        t2,
                        scale,
                        dkey_t2,
                        query_t,
                    }:
                        # for i in range(hs):
                        # in the forward pass this was:
                        # preatt_bth[t2] += (query_t[i] * key_t2[i]) * scale
                        # so now we have:
                        dquery_t.unsafe_store(
                            iv,
                            dquery_t.unsafe_load[width=width](iv)
                            + key_t2.unsafe_load[width=width](iv)
                            * dpreatt_bth[unsafe_offset=t2]
                            * scale,
                        )
                        dkey_t2.unsafe_store(
                            iv,
                            dkey_t2.unsafe_load[width=width](iv)
                            + query_t.unsafe_load[width=width](iv)
                            * dpreatt_bth[unsafe_offset=t2]
                            * scale,
                        )

                    vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](hs, _op2)

    parallelize(_calc, B)


def gelu_forward(
    vout: FloatPtr,
    inp: FloatPtr,
    N: Int,
):
    var s: FLOAT = sqrt(2.0 / M_PI)

    var num_vectorize = N // NUM_PARALLELIZE

    def _calc(ip: Int) {imm}:
        def _op[width: Int](_iv: Int) {ip, num_vectorize, inp, s, vout}:
            var iv = ip * num_vectorize + _iv

            var x = inp.unsafe_load[width=width](iv)
            var cube = 0.044715 * pow(x, 3)
            vout.unsafe_store(iv, 0.5 * x * (1.0 + tanh(s * (x + cube))))

        vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](num_vectorize, _op)

    parallelize(_calc, NUM_PARALLELIZE)


def gelu_backward(
    dinp: FloatPtr,
    inp: FloatPtr,
    dout: FloatPtr,
    N: Int,
):
    var s: FLOAT = sqrt(2.0 / M_PI)
    var num_vectorize = N // NUM_PARALLELIZE

    def _calc(ip: Int) {imm}:
        def _op[width: Int](_iv: Int) {ip, num_vectorize, inp, s, dinp, dout}:
            var iv = ip * num_vectorize + _iv

            var x = inp.unsafe_load[width=width](iv)
            var cube = 0.044715 * pow(x, 3)
            var tanh_arg = s * (x + cube)
            var tanh_out = tanh(tanh_arg)
            var coshf_out = cosh(tanh_arg)
            var sech_out = FLOAT(1.0) / (coshf_out * coshf_out)
            var local_grad = 0.5 * (1.0 + tanh_out) + x * 0.5 * sech_out * s * (
                1.0 + 3.0 * 0.044715 * x * x
            )
            dinp.unsafe_store(
                iv,
                dinp.unsafe_load[width=width](iv)
                + local_grad * dout.unsafe_load[width=width](iv),
            )

        vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](num_vectorize, _op)

    parallelize(_calc, NUM_PARALLELIZE)


def residual_forward(
    vout: FloatPtr,
    inp1: FloatPtr,
    inp2: FloatPtr,
    N: Int,
):
    var num_vectorize = N // NUM_PARALLELIZE

    def _calc(ip: Int) {imm}:
        def _op[width: Int](_iv: Int) {ip, num_vectorize, vout, inp1, inp2}:
            var iv = ip * num_vectorize + _iv
            vout.unsafe_store(
                iv,
                inp1.unsafe_load[width=width](iv)
                + inp2.unsafe_load[width=width](iv),
            )  # scale and shift it

        vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](num_vectorize, _op)

    parallelize(_calc, NUM_PARALLELIZE)


def residual_backward(
    dinp1: FloatPtr,
    dinp2: FloatPtr,
    dout: FloatPtr,
    N: Int,
):
    var num_vectorize = N // NUM_PARALLELIZE

    def _calc(ip: Int) {imm}:
        def _op[width: Int](_iv: Int) {ip, num_vectorize, dinp1, dinp2, dout}:
            var iv = ip * num_vectorize + _iv

            dinp1.unsafe_store(
                iv,
                dinp1.unsafe_load[width=width](iv)
                + dout.unsafe_load[width=width](iv),
            )  # scale and shift it
            dinp2.unsafe_store(
                iv,
                dinp2.unsafe_load[width=width](iv)
                + dout.unsafe_load[width=width](iv),
            )  # scale and shift it

        vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](num_vectorize, _op)

    parallelize(_calc, NUM_PARALLELIZE)


def softmax_forward(
    probs: FloatPtr,
    logits: FloatPtr,
    B: Int,
    T: Int,
    V: Int,
    Vp: Int,
):
    # output: probs are (B,T,Vp) of the probabilities (sums to 1.0 in each b,t position)
    # input: logits is (B,T,Vp) of the unnormalized log probabilities
    # Vp is the padded vocab size (for efficiency), V is the "real" vocab size
    # example: Vp is 50304 and V is 50257

    def _calc(b: Int) {imm}:
        # for b in range(B):
        for t in range(T):
            # probs <- softmax(logits)
            var logits_bt: FloatPtr = logits.unsafe_offset(b * T * Vp).unsafe_offset(t * Vp)
            var probs_bt: FloatPtr = probs.unsafe_offset(b * T * Vp).unsafe_offset(t * Vp)

            var maxval: FLOAT = FLOAT.min_finite
            for i in range(V):
                if logits_bt[unsafe_offset=i] > maxval:
                    maxval = logits_bt[unsafe_offset=i]

            var sum: FLOAT = 0.0

            def _op[width: Int](iv: Int) {probs_bt, logits_bt, maxval, mut sum}:
                probs_bt.unsafe_store(
                    iv, exp(logits_bt.unsafe_load[width=width](iv) - maxval)
                )
                sum += probs_bt.unsafe_load[width=width](iv).reduce_add[1]()

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](V, _op)

            def _op2[width: Int](iv: Int) {probs_bt, sum}:
                probs_bt.unsafe_store(
                    iv, probs_bt.unsafe_load[width=width](iv) / sum
                )  # scale and shift it

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](V, _op2)

            # for extra super safety we may wish to include this too,
            # forcing the probabilities here to be zero, but it shouldn't matter

            unsafe_memset_zero(probs_bt.unsafe_offset(V), Vp - V)

    parallelize(_calc, B)


def crossentropy_forward(
    losses: FloatPtr,
    probs: FloatPtr,
    targets: IntPtr,
    B: Int,
    T: Int,
    Vp: Int,
):
    # output: losses is (B,T) of the individual losses at each position
    # input: probs are (B,T,Vp) of the probabilities
    # input: targets is (B,T) of integers giving the correct index in logits

    def _calc(b: Int) {imm}:
        for t in range(T):  # todo
            # loss = -log(probs[target])
            var probs_bt: FloatPtr = probs.unsafe_offset(b * T * Vp).unsafe_offset(t * Vp)
            var ix = targets[unsafe_offset=b * T + t]
            losses[unsafe_offset=b * T + t] = -log(probs_bt.unsafe_load(ix))

    parallelize(_calc, B)


def crossentropy_softmax_backward(
    dlogits: FloatPtr,
    dlosses: FloatPtr,
    probs: FloatPtr,
    targets: IntPtr,
    B: Int,
    T: Int,
    V: Int,
    Vp: Int,
):
    # backwards through both softmax and crossentropy

    def _calc(b: Int) {imm}:
        for t in range(T):
            var dlogits_bt: FloatPtr = dlogits.unsafe_offset(b * T * Vp).unsafe_offset(t * Vp)
            var probs_bt: FloatPtr = probs.unsafe_offset(b * T * Vp).unsafe_offset(t * Vp)
            var dloss: FLOAT = dlosses[unsafe_offset=b * T + t]
            var ix = targets[unsafe_offset=b * T + t]

            def _op[width: Int](iv: Int) {dlogits_bt, probs_bt, dloss}:
                dlogits_bt.unsafe_store(
                    iv,
                    dlogits_bt.unsafe_load[width=width](iv)
                    + probs_bt.unsafe_load[width=width](iv) * dloss,
                )

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](V, _op)

            if ix >= 0 and ix < INT(V):
                dlogits_bt.unsafe_store(ix, dlogits_bt.unsafe_load(ix) - dloss)

    parallelize(_calc, B)


# ----------------------------------------------------------------------------
# GPT-2 model definition

# the parameters of the model

comptime NUM_PARAMETER_TENSORS = 16


struct ParameterTensors(Copyable, Movable):
    var params_memory: FloatPtr

    var wte: FloatPtr  # (V, C)
    var wpe: FloatPtr  # (maxT, C)
    var ln1w: FloatPtr  # (L, C)
    var ln1b: FloatPtr  # (L, C)
    var qkvw: FloatPtr  # (L, 3*C, C)
    var qkvb: FloatPtr  # (L, 3*C)
    var attprojw: FloatPtr  # (L, C, C)
    var attprojb: FloatPtr  # (L, C)
    var ln2w: FloatPtr  # (L, C)
    var ln2b: FloatPtr  # (L, C)
    var fcw: FloatPtr  # (L, 4*C, C)
    var fcb: FloatPtr  # (L, 4*C)
    var fcprojw: FloatPtr  # (L, C, 4*C)
    var fcprojb: FloatPtr  # (L, C)
    var lnfw: FloatPtr  # (C)
    var lnfb: FloatPtr  # (C)

    def __init__(
        out self,
        param_sizes: Array[Int, NUM_PARAMETER_TENSORS],
    ):
        var num_parameters: Int = 0

        for i in range(NUM_PARAMETER_TENSORS):
            num_parameters += param_sizes[i]

        # malloc all parameters all at once
        self.params_memory = unsafe_alloc[Scalar[dtype]](num_parameters)

        # assign all the tensors
        var it: FloatPtr = self.params_memory
        self.wte = it
        it = it.unsafe_offset(param_sizes[0])
        self.wpe = it
        it = it.unsafe_offset(param_sizes[1])
        self.ln1w = it
        it = it.unsafe_offset(param_sizes[2])
        self.ln1b = it
        it = it.unsafe_offset(param_sizes[3])
        self.qkvw = it
        it = it.unsafe_offset(param_sizes[4])
        self.qkvb = it
        it = it.unsafe_offset(param_sizes[5])
        self.attprojw = it
        it = it.unsafe_offset(param_sizes[6])
        self.attprojb = it
        it = it.unsafe_offset(param_sizes[7])
        self.ln2w = it
        it = it.unsafe_offset(param_sizes[8])
        self.ln2b = it
        it = it.unsafe_offset(param_sizes[9])
        self.fcw = it
        it = it.unsafe_offset(param_sizes[10])
        self.fcb = it
        it = it.unsafe_offset(param_sizes[11])
        self.fcprojw = it
        it = it.unsafe_offset(param_sizes[12])
        self.fcprojb = it
        it = it.unsafe_offset(param_sizes[13])
        self.lnfw = it
        it = it.unsafe_offset(param_sizes[14])
        self.lnfb = it


comptime NUM_ACTIVATION_TENSORS = 23


struct ActivationTensors(Copyable, Movable):
    var acts_memory: FloatPtr

    var encoded: FloatPtr  # (B, T, C)
    var ln1: FloatPtr  # (L, B, T, C)
    var ln1_mean: FloatPtr  # (L, B, T)
    var ln1_rstd: FloatPtr  # (L, B, T)
    var qkv: FloatPtr  # (L, B, T, 3*C)
    var atty: FloatPtr  # (L, B, T, C)
    var preatt: FloatPtr  # (L, B, NH, T, T)
    var att: FloatPtr  # (L, B, NH, T, T)
    var attproj: FloatPtr  # (L, B, T, C)
    var residual2: FloatPtr  # (L, B, T, C)
    var ln2: FloatPtr  # (L, B, T, C)
    var ln2_mean: FloatPtr  # (L, B, T)
    var ln2_rstd: FloatPtr  # (L, B, T)
    var fch: FloatPtr  # (L, B, T, 4*C)
    var fch_gelu: FloatPtr  # (L, B, T, 4*C)
    var fcproj: FloatPtr  # (L, B, T, C)
    var residual3: FloatPtr  # (L, B, T, C)
    var lnf: FloatPtr  # (B, T, C)
    var lnf_mean: FloatPtr  # (B, T)
    var lnf_rstd: FloatPtr  # (B, T)
    var logits: FloatPtr  # (B, T, V)
    var probs: FloatPtr  # (B, T, V)
    var losses: FloatPtr  # (B, T)

    def __init__(
        out self,
        act_sizes: Array[Int, NUM_ACTIVATION_TENSORS],
    ):
        var num_activations: Int = 0

        for i in range(NUM_ACTIVATION_TENSORS):
            num_activations += act_sizes[i]

        # malloc all activations all at once
        self.acts_memory = unsafe_alloc[Scalar[dtype]](num_activations)

        # assign all the tensors
        var it: FloatPtr = self.acts_memory
        self.encoded = it
        it = it.unsafe_offset(act_sizes[0])
        self.ln1 = it
        it = it.unsafe_offset(act_sizes[1])
        self.ln1_mean = it
        it = it.unsafe_offset(act_sizes[2])
        self.ln1_rstd = it
        it = it.unsafe_offset(act_sizes[3])
        self.qkv = it
        it = it.unsafe_offset(act_sizes[4])
        self.atty = it
        it = it.unsafe_offset(act_sizes[5])
        self.preatt = it
        it = it.unsafe_offset(act_sizes[6])
        self.att = it
        it = it.unsafe_offset(act_sizes[7])
        self.attproj = it
        it = it.unsafe_offset(act_sizes[8])
        self.residual2 = it
        it = it.unsafe_offset(act_sizes[9])
        self.ln2 = it
        it = it.unsafe_offset(act_sizes[10])
        self.ln2_mean = it
        it = it.unsafe_offset(act_sizes[11])
        self.ln2_rstd = it
        it = it.unsafe_offset(act_sizes[12])
        self.fch = it
        it = it.unsafe_offset(act_sizes[13])
        self.fch_gelu = it
        it = it.unsafe_offset(act_sizes[14])
        self.fcproj = it
        it = it.unsafe_offset(act_sizes[15])
        self.residual3 = it
        it = it.unsafe_offset(act_sizes[16])
        self.lnf = it
        it = it.unsafe_offset(act_sizes[17])
        self.lnf_mean = it
        it = it.unsafe_offset(act_sizes[18])
        self.lnf_rstd = it
        it = it.unsafe_offset(act_sizes[19])
        self.logits = it
        it = it.unsafe_offset(act_sizes[20])
        self.probs = it
        it = it.unsafe_offset(act_sizes[21])
        self.losses = it


@fieldwise_init
struct GPT2Config:
    var max_seq_len: Int  # max sequence length, e.g. 1024
    var vocab_size: Int  # vocab size, e.g. 50257
    var num_layers: Int  # number of layers, e.g. 12
    var num_heads: Int  # number of heads in attention, e.g. 12
    var channels: Int  # number of channels, e.g. 768
    var padded_vocab_size: Int  # padded to e.g. %128==0, 50304


struct GPT2:
    var config: GPT2Config
    # the weights of the model, and their sizes
    var params: ParameterTensors
    var param_sizes: Array[Int, NUM_PARAMETER_TENSORS]
    var params_memory: FloatPtr
    var num_parameters: Int
    # gradients of the weights (lazily allocated in backward)
    var grads: Optional[ParameterTensors]
    # buffers for the AdamW optimizer (lazily allocated in update)
    var m_memory: Optional[FloatPtr]
    var v_memory: Optional[FloatPtr]
    # the activations of the model, and their sizes (lazily allocated in forward)
    var acts: Optional[ActivationTensors]
    var act_sizes: Array[Int, NUM_ACTIVATION_TENSORS]
    var num_activations: Int
    # gradients of the activations (lazily allocated in backward)
    var grads_acts: Optional[ActivationTensors]
    # other run state configuration
    var batch_size: Int  # the batch size (B) of current forward pass
    var seq_len: Int  # the sequence length (T) of current forward pass
    var inputs: Optional[
        IntPtr
    ]  # the input tokens for the current forward pass
    var targets: Optional[
        IntPtr
    ]  # the target tokens for the current forward pass
    var mean_loss: FLOAT  # after a forward pass with targets, will be populated with the mean loss
    var checkpoint_path: String

    def __init__(out self, checkpoint_path: String) raises:
        self.checkpoint_path = checkpoint_path

        self.param_sizes = Array[Int, NUM_PARAMETER_TENSORS](fill=0)
        self.act_sizes = Array[Int, NUM_ACTIVATION_TENSORS](fill=0)

        var model_file = open(checkpoint_path, "r")
        var model_header = Array[Int32, 256](fill=0)

        read_to_buf(model_header, model_file)

        if model_header[0] != 20240326:
            raise Error(t"Bad magic model file {model_header[0]}")
        if model_header[1] != 3:
            raise Error(t"Bad version in model file {model_header[1]}")

        # read in hyperparameters

        self.config = GPT2Config(
            Int(model_header[2]),
            Int(model_header[3]),
            Int(model_header[4]),
            Int(model_header[5]),
            Int(model_header[6]),
            Int(model_header[7]),
        )

        var maxT: Int = self.config.max_seq_len
        var L: Int = self.config.num_layers
        var C: Int = self.config.channels
        var Vp: Int = self.config.padded_vocab_size

        # allocate space for all the parameters and read them in
        self.param_sizes[0] = Vp * C
        self.param_sizes[1] = maxT * C
        self.param_sizes[2] = L * C
        self.param_sizes[3] = L * C
        self.param_sizes[4] = L * (3 * C) * C
        self.param_sizes[5] = L * (3 * C)
        self.param_sizes[6] = L * C * C
        self.param_sizes[7] = L * C
        self.param_sizes[8] = L * C
        self.param_sizes[9] = L * C
        self.param_sizes[10] = L * (4 * C) * C
        self.param_sizes[11] = L * (4 * C)
        self.param_sizes[12] = L * C * (4 * C)
        self.param_sizes[13] = L * C
        self.param_sizes[14] = C
        self.param_sizes[15] = C

        # cound the number of paramaters
        var num_parameters: Int = 0

        for i in range(NUM_PARAMETER_TENSORS):
            num_parameters += self.param_sizes[i]

        self.num_parameters = num_parameters

        # read in all the parameters from file
        self.params = ParameterTensors(self.param_sizes)
        self.params_memory = self.params.params_memory

        read_to_dtype_pointer[DType.float32](
            self.params_memory, model_file, num_parameters
        )
        model_file^.close()

        # other inits (lazily allocated later)
        self.acts = None
        self.num_activations = 0  # for now

        self.grads = None
        self.grads_acts = None
        self.m_memory = None
        self.v_memory = None
        self.inputs = None
        self.targets = None
        self.batch_size = 0
        self.seq_len = 0
        self.mean_loss = -1.0  # -1.0 will designate no loss

        print("[GPT-2]")
        print("max_seq_len:", self.config.max_seq_len)
        print("vocab_size:", self.config.vocab_size)
        print("padded_vocab_size:", self.config.padded_vocab_size)
        print("num_layers:", self.config.num_layers)
        print("num_heads:", self.config.num_heads)
        print("channels:", self.config.channels)

        print("num_parameters:", num_parameters)

    def forward(
        mut self,
        inputs: IntPtr,
        targets: Optional[IntPtr],
        B: Int,
        T: Int,
    ):
        # targets are optional and could be None

        # convenience parameters
        var V: Int = self.config.vocab_size
        var Vp: Int = self.config.padded_vocab_size
        var L: Int = self.config.num_layers
        var NH: Int = self.config.num_heads
        var C: Int = self.config.channels

        # allocate space for all the activations if needed (done here, lazily)
        if not self.acts:
            # record the current B,T as well
            self.batch_size = B
            self.seq_len = T

            # and now allocate the space
            self.act_sizes[0] = B * T * C
            self.act_sizes[1] = L * B * T * C
            self.act_sizes[2] = L * B * T
            self.act_sizes[3] = L * B * T
            self.act_sizes[4] = L * B * T * 3 * C
            self.act_sizes[5] = L * B * T * C
            self.act_sizes[6] = L * B * NH * T * T
            self.act_sizes[7] = L * B * NH * T * T
            self.act_sizes[8] = L * B * T * C
            self.act_sizes[9] = L * B * T * C
            self.act_sizes[10] = L * B * T * C
            self.act_sizes[11] = L * B * T
            self.act_sizes[12] = L * B * T
            self.act_sizes[13] = L * B * T * 4 * C
            self.act_sizes[14] = L * B * T * 4 * C
            self.act_sizes[15] = L * B * T * C
            self.act_sizes[16] = L * B * T * C
            self.act_sizes[17] = B * T * C
            self.act_sizes[18] = B * T
            self.act_sizes[19] = B * T
            self.act_sizes[20] = B * T * Vp
            self.act_sizes[21] = B * T * Vp
            self.act_sizes[22] = B * T

            var num_activations: Int = 0
            for i in range(NUM_ACTIVATION_TENSORS):
                num_activations += self.act_sizes[i]

            print("num_activations:", num_activations)

            self.acts = ActivationTensors(self.act_sizes)
            self.num_activations = num_activations
            # also create memory for caching inputs and targets

            self.inputs = unsafe_alloc[Scalar[dtype_int]](B * T)
            self.targets = unsafe_alloc[Scalar[dtype_int]](B * T)

        else:
            # validate B,T is no larger than what was previously allocated
            # in principle, we could re-allocate a larger chunk of memory, for now we just error out
            if B > self.batch_size or T > self.seq_len:
                print(
                    "Error: batch size or sequence length is inadequately large"
                )
                # print("Model: B=%d T=%d, Desired: B=%d T=%d\n", self.batch_size, self.seq_len, B, T)

        # cache the inputs/targets
        unsafe_memcpy(dest=self.inputs.value(), src=inputs, count=B * T)

        if targets:
            unsafe_memcpy(dest=self.targets.value(), src=targets.value(), count=B * T)

        # forward pass

        ref acts = self.acts.value()
        var residual: FloatPtr
        encoder_forward(
            acts.encoded, inputs, self.params.wte, self.params.wpe, B, T, C
        )  # encoding goes into residual[0]

        for l in range(L):
            residual = acts.residual3.unsafe_offset((l - 1) * B * T * C)

            if l == 0:
                residual = acts.encoded

            # get the pointers of the weights for this layer
            var l_ln1w: FloatPtr = self.params.ln1w.unsafe_offset(l * C)
            var l_ln1b: FloatPtr = self.params.ln1b.unsafe_offset(l * C)
            var l_qkvw: FloatPtr = self.params.qkvw.unsafe_offset(l * 3 * C * C)
            var l_qkvb: FloatPtr = self.params.qkvb.unsafe_offset(l * 3 * C)
            var l_attprojw: FloatPtr = self.params.attprojw.unsafe_offset(l * C * C)
            var l_attprojb: FloatPtr = self.params.attprojb.unsafe_offset(l * C)
            var l_ln2w: FloatPtr = self.params.ln2w.unsafe_offset(l * C)
            var l_ln2b: FloatPtr = self.params.ln2b.unsafe_offset(l * C)
            var l_fcw: FloatPtr = self.params.fcw.unsafe_offset(l * 4 * C * C)
            var l_fcb: FloatPtr = self.params.fcb.unsafe_offset(l * 4 * C)
            var l_fcprojw: FloatPtr = self.params.fcprojw.unsafe_offset(l * C * 4 * C)
            var l_fcprojb: FloatPtr = self.params.fcprojb.unsafe_offset(l * C)

            # get the pointers of the activations for this layer
            var l_ln1: FloatPtr = acts.ln1.unsafe_offset(l * B * T * C)
            var l_ln1_mean: FloatPtr = acts.ln1_mean.unsafe_offset(l * B * T)
            var l_ln1_rstd: FloatPtr = acts.ln1_rstd.unsafe_offset(l * B * T)
            var l_qkv: FloatPtr = acts.qkv.unsafe_offset(l * B * T * 3 * C)
            var l_atty: FloatPtr = acts.atty.unsafe_offset(l * B * T * C)
            var l_preatt: FloatPtr = acts.preatt.unsafe_offset(l * B * NH * T * T)
            var l_att: FloatPtr = acts.att.unsafe_offset(l * B * NH * T * T)
            var l_attproj: FloatPtr = acts.attproj.unsafe_offset(l * B * T * C)
            var l_residual2: FloatPtr = acts.residual2.unsafe_offset(l * B * T * C)
            var l_ln2: FloatPtr = acts.ln2.unsafe_offset(l * B * T * C)
            var l_ln2_mean: FloatPtr = acts.ln2_mean.unsafe_offset(l * B * T)
            var l_ln2_rstd: FloatPtr = acts.ln2_rstd.unsafe_offset(l * B * T)
            var l_fch: FloatPtr = acts.fch.unsafe_offset(l * B * T * 4 * C)
            var l_fch_gelu: FloatPtr = acts.fch_gelu.unsafe_offset(l * B * T * 4 * C)
            var l_fcproj: FloatPtr = acts.fcproj.unsafe_offset(l * B * T * C)
            var l_residual3: FloatPtr = acts.residual3.unsafe_offset(l * B * T * C)

            # now do the forward pass

            layernorm_forward(
                l_ln1, l_ln1_mean, l_ln1_rstd, residual, l_ln1w, l_ln1b, B, T, C
            )
            matmul_forward(l_qkv, l_ln1, l_qkvw, l_qkvb, B, T, C, 3 * C)
            attention_forward(l_atty, l_preatt, l_att, l_qkv, B, T, C, NH)
            matmul_forward(
                l_attproj, l_atty, l_attprojw, l_attprojb, B, T, C, C
            )
            residual_forward(l_residual2, residual, l_attproj, B * T * C)
            layernorm_forward(
                l_ln2,
                l_ln2_mean,
                l_ln2_rstd,
                l_residual2,
                l_ln2w,
                l_ln2b,
                B,
                T,
                C,
            )
            matmul_forward(l_fch, l_ln2, l_fcw, l_fcb, B, T, C, 4 * C)
            gelu_forward(l_fch_gelu, l_fch, B * T * 4 * C)
            matmul_forward(
                l_fcproj, l_fch_gelu, l_fcprojw, l_fcprojb, B, T, 4 * C, C
            )
            residual_forward(l_residual3, l_residual2, l_fcproj, B * T * C)

        residual = (
            acts.residual3.unsafe_offset((L - 1) * B * T * C)
        )  # last residual is in residual3
        layernorm_forward(
            acts.lnf,
            acts.lnf_mean,
            acts.lnf_rstd,
            residual,
            self.params.lnfw,
            self.params.lnfb,
            B,
            T,
            C,
        )
        matmul_forward(
            acts.logits, acts.lnf, self.params.wte, None, B, T, C, Vp
        )
        softmax_forward(acts.probs, acts.logits, B, T, V, Vp)

        # also forward the cross-entropy loss function if we have the targets
        if targets:
            crossentropy_forward(
                acts.losses, acts.probs, targets.value(), B, T, Vp
            )
            # for convenience also evaluate the mean loss
            var mean_loss: FLOAT = 0.0
            for i in range(B * T):
                mean_loss += acts.losses[unsafe_offset=i]
            mean_loss /= FLOAT(B * T)
            self.mean_loss = mean_loss
        else:
            # if we don't have targets, we don't have a loss
            self.mean_loss = -1.0

    def zero_grad(mut self):
        if self.grads:
            unsafe_memset_zero(self.grads.value().params_memory, self.num_parameters)

        if self.grads_acts:
            unsafe_memset_zero(
                self.grads_acts.value().acts_memory, self.num_activations
            )

    def backward(mut self):
        # double check we forwarded previously, with targets
        if self.mean_loss == -1.0:
            print("Error: must forward with targets before backward\n")

        # lazily allocate the memory for gradients of the weights and activations, if needed
        if not self.grads:
            self.grads = ParameterTensors(self.param_sizes)
            self.grads_acts = ActivationTensors(self.act_sizes)
            self.zero_grad()

        # convenience shortcuts
        var B: Int = self.batch_size
        var T: Int = self.seq_len
        var V: Int = self.config.vocab_size
        var Vp: Int = self.config.padded_vocab_size
        var L: Int = self.config.num_layers
        var NH: Int = self.config.num_heads
        var C: Int = self.config.channels

        # references to the (now guaranteed allocated) tensor structs
        ref acts = self.acts.value()
        ref grads = self.grads.value()
        ref grads_acts = self.grads_acts.value()

        # backward pass

        # we kick off the chain rule by filling in dlosses with 1.0f/(B*T)
        # technically this is a small, inline backward() pass of calculating
        # total, final loss as the mean over all losses over all (B,T) positions in the batch

        var dloss_mean: FLOAT = FLOAT(1.0) / FLOAT(B * T)

        # Fill the gradient losses with the mean loss value
        def _fill_losses[width: Int](i: Int) {grads_acts, dloss_mean}:
            grads_acts.losses.unsafe_store[width=width](i, dloss_mean)

        vectorize[SIMD_WIDTH](B * T, _fill_losses)

        crossentropy_softmax_backward(
            grads_acts.logits,
            grads_acts.losses,
            acts.probs,
            self.targets.value(),
            B,
            T,
            V,
            Vp,
        )
        matmul_backward(
            grads_acts.lnf,
            grads.wte,
            None,
            grads_acts.logits,
            acts.lnf,
            self.params.wte,
            B,
            T,
            C,
            Vp,
        )
        var residual: FloatPtr = (
            acts.residual3.unsafe_offset((L - 1) * B * T * C)
        )  # last layer's residual
        var dresidual: FloatPtr = (
            grads_acts.residual3.unsafe_offset((L - 1) * B * T * C)
        )  # write to last layer's residual
        layernorm_backward(
            dresidual,
            grads.lnfw,
            grads.lnfb,
            grads_acts.lnf,
            residual,
            self.params.lnfw,
            acts.lnf_mean,
            acts.lnf_rstd,
            B,
            T,
            C,
        )

        for l in range(L - 1, -1, -1):
            var residual = acts.encoded
            var dresidual = grads_acts.encoded
            if l != 0:
                residual = acts.residual3.unsafe_offset((l - 1) * B * T * C)
                dresidual = grads_acts.residual3.unsafe_offset((l - 1) * B * T * C)

            # get the pointers of the weights for this layer
            var l_ln1w: FloatPtr = self.params.ln1w.unsafe_offset(l * C)
            var l_qkvw: FloatPtr = self.params.qkvw.unsafe_offset(l * 3 * C * C)
            var l_attprojw: FloatPtr = self.params.attprojw.unsafe_offset(l * C * C)
            var l_ln2w: FloatPtr = self.params.ln2w.unsafe_offset(l * C)
            var l_fcw: FloatPtr = self.params.fcw.unsafe_offset(l * 4 * C * C)
            var l_fcprojw: FloatPtr = self.params.fcprojw.unsafe_offset(l * C * 4 * C)
            # get the pointers of the gradients of the weights for this layer
            var dl_ln1w: FloatPtr = grads.ln1w.unsafe_offset(l * C)
            var dl_ln1b: FloatPtr = grads.ln1b.unsafe_offset(l * C)
            var dl_qkvw: FloatPtr = grads.qkvw.unsafe_offset(l * 3 * C * C)
            var dl_qkvb: FloatPtr = grads.qkvb.unsafe_offset(l * 3 * C)
            var dl_attprojw: FloatPtr = grads.attprojw.unsafe_offset(l * C * C)
            var dl_attprojb: FloatPtr = grads.attprojb.unsafe_offset(l * C)
            var dl_ln2w: FloatPtr = grads.ln2w.unsafe_offset(l * C)
            var dl_ln2b: FloatPtr = grads.ln2b.unsafe_offset(l * C)
            var dl_fcw: FloatPtr = grads.fcw.unsafe_offset(l * 4 * C * C)
            var dl_fcb: FloatPtr = grads.fcb.unsafe_offset(l * 4 * C)
            var dl_fcprojw: FloatPtr = grads.fcprojw.unsafe_offset(l * C * 4 * C)
            var dl_fcprojb: FloatPtr = grads.fcprojb.unsafe_offset(l * C)
            # get the pointers of the activations for this layer
            var l_ln1: FloatPtr = acts.ln1.unsafe_offset(l * B * T * C)
            var l_ln1_mean: FloatPtr = acts.ln1_mean.unsafe_offset(l * B * T)
            var l_ln1_rstd: FloatPtr = acts.ln1_rstd.unsafe_offset(l * B * T)
            var l_qkv: FloatPtr = acts.qkv.unsafe_offset(l * B * T * 3 * C)
            var l_atty: FloatPtr = acts.atty.unsafe_offset(l * B * T * C)
            var l_att: FloatPtr = acts.att.unsafe_offset(l * B * NH * T * T)
            var l_residual2: FloatPtr = acts.residual2.unsafe_offset(l * B * T * C)
            var l_ln2: FloatPtr = acts.ln2.unsafe_offset(l * B * T * C)
            var l_ln2_mean: FloatPtr = acts.ln2_mean.unsafe_offset(l * B * T)
            var l_ln2_rstd: FloatPtr = acts.ln2_rstd.unsafe_offset(l * B * T)
            var l_fch: FloatPtr = acts.fch.unsafe_offset(l * B * T * 4 * C)
            var l_fch_gelu: FloatPtr = acts.fch_gelu.unsafe_offset(l * B * T * 4 * C)
            # get the pointers of the gradients of the activations for this layer
            var dl_ln1: FloatPtr = grads_acts.ln1.unsafe_offset(l * B * T * C)
            var dl_qkv: FloatPtr = grads_acts.qkv.unsafe_offset(l * B * T * 3 * C)
            var dl_atty: FloatPtr = grads_acts.atty.unsafe_offset(l * B * T * C)
            var dl_preatt: FloatPtr = grads_acts.preatt.unsafe_offset(l * B * NH * T * T)
            var dl_att: FloatPtr = grads_acts.att.unsafe_offset(l * B * NH * T * T)
            var dl_attproj: FloatPtr = grads_acts.attproj.unsafe_offset(l * B * T * C)
            var dl_residual2: FloatPtr = grads_acts.residual2.unsafe_offset(l * B * T * C)
            var dl_ln2: FloatPtr = grads_acts.ln2.unsafe_offset(l * B * T * C)
            var dl_fch: FloatPtr = grads_acts.fch.unsafe_offset(l * B * T * 4 * C)
            var dl_fch_gelu: FloatPtr = grads_acts.fch_gelu.unsafe_offset(l * B * T * 4 * C)
            var dl_fcproj: FloatPtr = grads_acts.fcproj.unsafe_offset(l * B * T * C)
            var dl_residual3: FloatPtr = grads_acts.residual3.unsafe_offset(l * B * T * C)

            # backprop this layer
            residual_backward(dl_residual2, dl_fcproj, dl_residual3, B * T * C)
            matmul_backward(
                dl_fch_gelu,
                dl_fcprojw,
                dl_fcprojb,
                dl_fcproj,
                l_fch_gelu,
                l_fcprojw,
                B,
                T,
                4 * C,
                C,
            )
            gelu_backward(dl_fch, l_fch, dl_fch_gelu, B * T * 4 * C)
            matmul_backward(
                dl_ln2, dl_fcw, dl_fcb, dl_fch, l_ln2, l_fcw, B, T, C, 4 * C
            )
            layernorm_backward(
                dl_residual2,
                dl_ln2w,
                dl_ln2b,
                dl_ln2,
                l_residual2,
                l_ln2w,
                l_ln2_mean,
                l_ln2_rstd,
                B,
                T,
                C,
            )
            residual_backward(dresidual, dl_attproj, dl_residual2, B * T * C)
            matmul_backward(
                dl_atty,
                dl_attprojw,
                dl_attprojb,
                dl_attproj,
                l_atty,
                l_attprojw,
                B,
                T,
                C,
                C,
            )
            attention_backward(
                dl_qkv, dl_preatt, dl_att, dl_atty, l_qkv, l_att, B, T, C, NH
            )
            matmul_backward(
                dl_ln1, dl_qkvw, dl_qkvb, dl_qkv, l_ln1, l_qkvw, B, T, C, 3 * C
            )
            layernorm_backward(
                dresidual,
                dl_ln1w,
                dl_ln1b,
                dl_ln1,
                residual,
                l_ln1w,
                l_ln1_mean,
                l_ln1_rstd,
                B,
                T,
                C,
            )

        encoder_backward(
            grads.wte,
            grads.wpe,
            grads_acts.encoded,
            self.inputs.value(),
            B,
            T,
            C,
        )

    def update(
        mut self,
        learning_rate: FLOAT,
        beta1: FLOAT,
        beta2: FLOAT,
        eps: FLOAT,
        weight_decay: FLOAT,
        t: Int,
    ):
        # reference: https:#pytorch.org/docs/stable/generated/torch.optim.AdamW.html

        # lazily allocate the memory for m_memory and v_memory
        if not self.m_memory:
            self.m_memory = unsafe_alloc[Scalar[dtype]](self.num_parameters)
            self.v_memory = unsafe_alloc[Scalar[dtype]](self.num_parameters)

            unsafe_memset_zero(self.m_memory.value(), self.num_parameters)
            unsafe_memset_zero(self.v_memory.value(), self.num_parameters)

        # local copies of the pointers for the update loop
        var params_memory = self.params_memory
        var grads_memory = self.grads.value().params_memory
        var m_memory = self.m_memory.value()
        var v_memory = self.v_memory.value()

        var num_vectorize = self.num_parameters // NUM_PARALLELIZE

        def _calc(ip: Int) {imm}:
            def _op[
                width: Int
            ](_iv: Int) {
                ip,
                num_vectorize,
                params_memory,
                grads_memory,
                m_memory,
                v_memory,
                learning_rate,
                beta1,
                beta2,
                eps,
                weight_decay,
                t,
            }:
                var iv = ip * num_vectorize + _iv
                var param = params_memory.unsafe_load[width=width](iv)
                var grad = grads_memory.unsafe_load[width=width](iv)

                # update the first moment (momentum)
                var m = (
                    beta1 * m_memory.unsafe_load[width=width](iv)
                    + (1.0 - beta1) * grad
                )
                # update the second moment (RMSprop)
                var v = (
                    beta2 * v_memory.unsafe_load[width=width](iv)
                    + (1.0 - beta2) * grad * grad
                )
                # bias-correct both moments
                var m_hat = m / (1.0 - pow(beta1, t))
                var v_hat = v / (1.0 - pow(beta2, t))

                # update
                m_memory.unsafe_store(iv, m)
                v_memory.unsafe_store(iv, v)
                params_memory.unsafe_store(
                    iv,
                    params_memory.unsafe_load[width=width](iv)
                    - learning_rate
                    * (m_hat / (sqrt(v_hat) + eps) + weight_decay * param),
                )

            vectorize[SIMD_WIDTH, unroll_factor=UNROLL_FACTOR](
                num_vectorize, _op
            )

        parallelize(_calc, NUM_PARALLELIZE)

    def __deinit__(deinit self):
        self.params_memory.unsafe_free()
        if self.grads:
            self.grads.value().params_memory.unsafe_free()
        if self.m_memory:
            self.m_memory.value().unsafe_free()
        if self.v_memory:
            self.v_memory.value().unsafe_free()
        if self.acts:
            self.acts.value().acts_memory.unsafe_free()
        if self.grads_acts:
            self.grads_acts.value().acts_memory.unsafe_free()
        if self.inputs:
            self.inputs.value().unsafe_free()
        if self.targets:
            self.targets.value().unsafe_free()


# ifndef TESTING
# if we are TESTING (see test_gpt2.c), we'll skip the maiN:Int32 below

# ----------------------------------------------------------------------------
# Mersenne Twister, numerically identical to torch (llm.c's llmc/rand.h)

comptime MERSENNE_STATE_M = 397
comptime MERSENNE_STATE_N = 624

comptime LMASK: UInt32 = 0x7FFFFFFF
comptime UMASK: UInt32 = 0x80000000


struct mt19937_state(Movable):
    var left_: Int
    var next_: Int
    var state_: List[UInt32]
    var MATRIX_A: Array[UInt32, 2]

    def __init__(out self):
        self.left_ = 0
        self.next_ = 0
        self.state_ = List[UInt32](length=MERSENNE_STATE_N, fill=0)
        self.MATRIX_A = Array[UInt32, 2](fill=0)


def manual_seed(mut state: mt19937_state, seed: UInt32):
    state.MATRIX_A[0] = 0x0
    state.MATRIX_A[1] = 0x9908B0DF
    state.state_[0] = seed & 0xFFFFFFFF
    for j in range(1, MERSENNE_STATE_N):
        state.state_[j] = 1812433253 * (
            state.state_[j - 1] ^ (state.state_[j - 1] >> 30)
        ) + UInt32(j)
        state.state_[j] &= 0xFFFFFFFF
    state.left_ = 1
    state.next_ = 0


def next_state(mut state: mt19937_state):
    state.left_ = MERSENNE_STATE_N
    state.next_ = 0
    var y: UInt32
    var j = 0
    while j < MERSENNE_STATE_N - MERSENNE_STATE_M:
        y = (state.state_[j] & UMASK) | (state.state_[j + 1] & LMASK)
        state.state_[j] = (
            state.state_[j + MERSENNE_STATE_M]
            ^ (y >> 1)
            ^ state.MATRIX_A[Int(y & 0x1)]
        )
        j += 1
    while j < MERSENNE_STATE_N - 1:
        y = (state.state_[j] & UMASK) | (state.state_[j + 1] & LMASK)
        state.state_[j] = (
            state.state_[j + (MERSENNE_STATE_M - MERSENNE_STATE_N)]
            ^ (y >> 1)
            ^ state.MATRIX_A[Int(y & 0x1)]
        )
        j += 1
    y = (state.state_[MERSENNE_STATE_N - 1] & UMASK) | (state.state_[0] & LMASK)
    state.state_[MERSENNE_STATE_N - 1] = (
        state.state_[MERSENNE_STATE_M - 1] ^ (y >> 1) ^ state.MATRIX_A[Int(y & 0x1)]
    )


def randint32(mut state: mt19937_state) -> UInt32:
    if state.MATRIX_A[0] != 0 or state.MATRIX_A[1] != 0x9908B0DF:
        manual_seed(state, 5489)  # auto-initialize
    state.left_ -= 1
    if state.left_ <= 0:
        next_state(state)
    var y = state.state_[state.next_]
    state.next_ += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return y


def init_identity_permutation(mut data: List[Int], numel: Int):
    for i in range(numel):
        data[i] = i


def random_permutation(mut data: List[Int], numel: Int, mut state: mt19937_state):
    for i in range(numel - 1, 0, -1):
        # pick an index j in [0, i] with equal probability
        var j = Int(randint32(state) % UInt32(i + 1))
        # swap i <-> j
        var tmp = data[i]
        data[i] = data[j]
        data[j] = tmp


# ----------------------------------------------------------------------------
# Distributed Data Loader (llm.c's llmc/dataloader.h)
# reads and serves data shards. llm.c globs a filename pattern for the shards;
# this port takes the pattern as a literal file path, i.e. a single shard

comptime HEADER_SIZE = 256


struct DataLoader:
    # variables related to distributed training
    # each process/worker has to access different parts of the data
    var process_rank: Int
    var num_processes: Int
    # batch and token information
    var B: Int
    var T: Int
    var num_tokens: Int  # total number of tokens
    var shard_num_samples: Int  # total number of samples in the current shard per process
    # shards and current position
    var shard_filenames: List[String]  # all shards we want to iterate
    var current_shard_idx: Int  # the current shard we are reading from
    var current_sample_idx: Int  # the current sample we are reading from
    # file handle
    var tokens_file: FileHandle
    # data buffers
    var buffer: Pointer[Scalar[DType.uint16], MutUntrackedOrigin]  # we read data from file into this buffer
    var inputs: IntPtr  # input tokens into transformer
    var targets: IntPtr  # target tokens for the transformer
    # random shuffle related variables
    var shuffle_rng: mt19937_state
    var should_shuffle: Bool
    var shard_indices: List[Int]
    var intra_shard_indices: List[Int]
    # sizes in bytes
    var total_batch_size_bytes: Int  # total across all processes
    var local_batch_offset_bytes: Int  # inner-sample offset for this process
    var header_bytes: Int  # header size in bytes
    var file_size_bytes: Int

    def __init__(
        out self,
        filename_pattern: String,
        B: Int,
        T: Int,
        process_rank: Int,
        num_processes: Int,
        should_shuffle: Bool,
    ) raises:
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B
        self.T = T
        self.should_shuffle = should_shuffle
        self.header_bytes = HEADER_SIZE * SIZEOF_INT
        self.total_batch_size_bytes = (num_processes * (B * T)) * SIZEOF_UINT16
        self.local_batch_offset_bytes = process_rank * B * T * SIZEOF_UINT16

        # the list of data shards: the pattern itself (llm.c: glob of the pattern)
        if not exists(filename_pattern):
            raise Error(t"Error: failed to glob pattern: {filename_pattern}")
        self.shard_filenames = [filename_pattern]

        self.shuffle_rng = mt19937_state()
        self.shard_indices = List[Int]()
        self.intra_shard_indices = List[Int]()  # allocated per shard, allowing different shard sizes
        if should_shuffle:
            manual_seed(self.shuffle_rng, UInt32(42 + process_rank))
            self.shard_indices = List[Int](length=len(self.shard_filenames), fill=0)
            init_identity_permutation(self.shard_indices, len(self.shard_filenames))

        # allocate all the space we'll need
        self.buffer = unsafe_alloc[Scalar[DType.uint16]](B * T + 1)
        self.inputs = unsafe_alloc[Scalar[dtype_int]](B * T)
        self.targets = unsafe_alloc[Scalar[dtype_int]](B * T)

        # set by load_shard_ and reset below
        self.tokens_file = open(filename_pattern, "r")
        self.num_tokens = 0
        self.shard_num_samples = 0
        self.current_shard_idx = 0
        self.current_sample_idx = 0
        self.file_size_bytes = 0

        # inspect and validate all shards so we don't get any runtime errors later
        var ntok_total = 0
        for shard_index in range(len(self.shard_filenames)):
            var shard_ntok = self.load_shard_(shard_index)
            # we need at least one batch/shard, the way things are written right now.
            if shard_ntok < num_processes * B * T + 1:
                raise Error("Error: shard is smaller than one batch")
            ntok_total += shard_ntok
        self.num_tokens = ntok_total

        # reset the loader, to initialize it
        self.reset()

    def load_shard_(mut self, shard_index: Int) raises -> Int:
        var index = shard_index
        if self.should_shuffle:
            index = self.shard_indices[shard_index]
        var filename = self.shard_filenames[index]
        # open the input file for reading. also only a single file can be opened at a time
        self.tokens_file = open(filename, "r")
        # validate the header
        var header = Array[Int32, HEADER_SIZE](fill=0)
        _ = self.tokens_file.read(header)
        if header[0] != 20240520:
            raise Error(
                "Bad magic in the data file\n"
                "---> HINT: Are you passing in a correct file?\n"
                "---> HINT: The data encoding may have changed, re-run data"
                " prepro or refer again to README."
            )
        if header[1] != 1:
            raise Error("Bad version in data file")
        var ntok = Int(header[2])  # number of tokens in the file
        if ntok <= 0:
            raise Error("Error: no tokens in the data file")
        # determine the file size and make sure it is consistent with the number of tokens
        self.file_size_bytes = getsize(filename)
        var expected_file_size = HEADER_SIZE * SIZEOF_INT + ntok * SIZEOF_UINT16
        if self.file_size_bytes != expected_file_size:
            raise Error("Error: file size is not as expected")
        # -1 uint16_t due to us taking B*T+1 tokens but moving by B*T tokens
        self.shard_num_samples = (
            ntok * SIZEOF_UINT16 - SIZEOF_UINT16
        ) // self.total_batch_size_bytes
        return ntok

    def prepare_intra_shard_indices_(mut self):
        # shuffle the examples inside the shards
        self.intra_shard_indices = List[Int](length=self.shard_num_samples, fill=0)
        init_identity_permutation(self.intra_shard_indices, self.shard_num_samples)
        random_permutation(
            self.intra_shard_indices, self.shard_num_samples, self.shuffle_rng
        )

    def reset(mut self) raises:
        self.current_shard_idx = 0
        self.current_sample_idx = 0

        if self.should_shuffle:  # shuffle the shards
            random_permutation(
                self.shard_indices, len(self.shard_filenames), self.shuffle_rng
            )

        _ = self.load_shard_(self.current_shard_idx)

        if self.should_shuffle:
            self.prepare_intra_shard_indices_()

    def advance_(mut self) raises:
        if self.current_shard_idx == len(self.shard_filenames) - 1:
            # if we are at the last shard, we reset the loader and start a new epoch
            self.reset()
            return

        # advance the loader by loading the next data shard and resetting the position
        self.current_shard_idx = (self.current_shard_idx + 1) % len(
            self.shard_filenames
        )
        self.current_sample_idx = 0
        _ = self.load_shard_(self.current_shard_idx)

        if self.should_shuffle:
            self.prepare_intra_shard_indices_()

    def load_batch(mut self) raises:
        var idx = self.current_sample_idx
        if self.should_shuffle:
            idx = self.intra_shard_indices[self.current_sample_idx]
        var global_batch_offset_bytes = idx * self.total_batch_size_bytes
        var current_offset = (
            self.header_bytes
            + global_batch_offset_bytes
            + self.local_batch_offset_bytes
        )

        # read B*T+1 uint16_t tokens from the file into buffer
        _ = self.tokens_file.seek(current_offset)
        read_to_dtype_pointer[DType.uint16](
            self.buffer, self.tokens_file, self.B * self.T + 1
        )
        # decode the buffer into inputs and targets (cast to int)
        for i in range(self.B * self.T):
            self.inputs[unsafe_offset=i] = self.buffer[unsafe_offset=i].cast[dtype_int]()
            self.targets[unsafe_offset=i] = self.buffer[unsafe_offset=i + 1].cast[
                dtype_int
            ]()

    def next_batch(mut self) raises:
        # if the next batch would go past the end of the file, advance the loader
        if self.current_sample_idx >= self.shard_num_samples:
            self.advance_()
        self.load_batch()
        self.current_sample_idx += 1

    def __deinit__(deinit self):
        self.buffer.unsafe_free()
        self.inputs.unsafe_free()
        self.targets.unsafe_free()


# ----------------------------------------------------------------------------
# sampler


def random_u32(mut state: UInt64) -> UInt32:
    state ^= state >> 12
    state ^= state << 25
    state ^= state >> 27
    return ((state * RU32_HEX) >> 32).cast[DType.uint32]()


def random_f32(mut state: UInt64) -> Float32:
    return (random_u32(state) >> 8).cast[DType.float32]() / RF32_DIV


def sample_mult(probabilities: FloatPtr, n: Int, coin: FLOAT) -> Int:
    # sample index from probabilities (they must sum to 1!)
    # coin is a random number in [0, 1), usually from random_f32()
    var cdf: FLOAT = 0.0
    for i in range(n):
        cdf += probabilities[unsafe_offset=i]
        if coin < cdf:
            return i
    return n - 1


# ----------------------------------------------------------------------------
# Tokenizer (only supports decoding)
# this mojo version needs refinements, still buggy


struct Tokenizer:
    var vocab_size: Int
    var token_table: List[String]
    var init_ok: Int
    var eot_token: Int  # <|endoftext|> token id

    def __init__(out self, filename: String) raises:
        self.vocab_size = 0
        self.token_table = List[String]()
        self.init_ok = 0
        self.eot_token = 0

        var file: FileHandle

        try:
            file = open(filename, "r")
        except:
            print("---")
            print("WARNING: Failed to open the tokenizer file", filename)
            print("The Tokenizer is a new feature added April 14 2024.")
            print("Re-run `python train_gpt2.py` to write it")
            print("---")

            self.init_ok = 0
            return

        var header = Array[Int32, 256](fill=0)
        _ = file.read(header)

        if header[0] != 20240328:
            raise Error(t"Bad magic tokenizer file {header[0]}")
        var version = Int(header[1])
        self.vocab_size = Int(header[2])
        if version == 1:
            # version 1 didn't include the EOT token id
            # so we assume it is 50256, the EOT in GPT-2
            if self.vocab_size != 50257:  # let's be defensive here
                raise Error(t"Bad vocab size in tokenizer file {self.vocab_size}")
            self.eot_token = 50256
        elif version == 2:
            self.eot_token = Int(header[3])
        else:
            raise Error(
                t"Tokenizer model file {filename} has bad version: {version}"
            )

        for _ in range(self.vocab_size):
            var length = Int(file.read_bytes(1)[0])
            var str = String(from_utf8_lossy=file.read_bytes(length))
            if length > 0 and str.byte_length() > 0:
                self.token_table.append(str)
            else:
                self.token_table.append("")

        file^.close()
        self.init_ok = 1

    def decode(self, token_id: Int) -> String:
        if self.init_ok == 0:
            return ""

        if token_id >= 0 and token_id < self.vocab_size:
            return self.token_table[token_id]
        else:
            print(t"invalid token id {token_id}!")
            return ""

    def safe_printf(self, s: String):
        # the tokens are raw bytes, and we we only want to print the printable ones
        # many bytes can be various control codes, backspace, etc.
        if s.byte_length() == 0:
            return
        if s.as_bytes()[0] == 0:
            return
        # handle individual byte tokens
        # every token is asserted to be at least one byte so doing piece[1] is ok

        ### --- TODO
        # if (s[1] == '\0') {
        # unsigned char byte_val = piece[0];
        # if (!(isprint(byte_val) || isspace(byte_val))) {
        #    return; // weird byte, don't print it
        # }
        # }

        print(s, end="")


def read_to_buf[
    T: DType, n: Int
](mut buf: Array[Scalar[T], n], file_handle: FileHandle) raises -> None:
    _ = file_handle.read(buf)


def read_to_dtype_pointer[
    T: DType
](
    ptr: Pointer[Scalar[T], MutUntrackedOrigin],
    file_handle: FileHandle,
    size: Int,
) raises -> None:
    # Read directly into the pointer using read_bytes
    var bytes_to_read = size * size_of[Scalar[T]]()
    var bytes_data = file_handle.read_bytes(bytes_to_read)
    unsafe_memcpy(
        dest=ptr.unsafe_bitcast[UInt8](),
        src=bytes_data.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        count=bytes_to_read,
    )
    # keep bytes_data alive past the copy: unsafe_ptr() does not extend its
    # lifetime, and ASAP destruction would free it mid-memcpy
    _ = bytes_data


# ----------------------------------------------------------------------------
# main training loop


def main() raises:
    # build the GPT-2 model from a checkpoint
    var model = GPT2("gpt2_124M.bin")

    # build the DataLoaders from tokens files. for now use tiny_shakespeare if available, else tiny_stories
    var tiny_stories_train: String = "dev/data/tinystories/TinyStories_train.bin"
    var tiny_stories_val: String = "dev/data/tinystories/TinyStories_val.bin"
    var tiny_shakespeare_train: String = "dev/data/tinyshakespeare/tiny_shakespeare_train.bin"
    var tiny_shakespeare_val: String = "dev/data/tinyshakespeare/tiny_shakespeare_val.bin"
    var train_tokens: String = (
        tiny_shakespeare_train if exists(tiny_shakespeare_train) else tiny_stories_train
    )
    var val_tokens: String = (
        tiny_shakespeare_val if exists(tiny_shakespeare_val) else tiny_stories_val
    )

    comptime B: Int = 4
    comptime T: Int = 64
    var train_loader = DataLoader(train_tokens, B, T, 0, 1, True)
    var val_loader = DataLoader(val_tokens, B, T, 0, 1, False)
    print("train dataset num_batches:", train_loader.num_tokens // (B * T))
    print("val dataset num_batches:", val_loader.num_tokens // (B * T))
    var val_num_batches: Int = 5

    # build the Tokenizer
    var tokenizer = Tokenizer("gpt2_tokenizer.bin")

    # some memory for generating samples from the model
    var rng_state: UInt64 = 1337
    var gen_max_length: Int = 64
    var gen_tokens = unsafe_alloc[Scalar[dtype_int]](B * T)

    # train

    var elapsed_time_ms_total = 0.0

    for step in range(41):
        # once in a while estimate the validation loss
        if step % 10 == 0:
            var val_loss: FLOAT = 0.0
            val_loader.reset()
            for _ in range(val_num_batches):
                val_loader.next_batch()
                model.forward(val_loader.inputs, val_loader.targets, B, T)
                val_loss += model.mean_loss

            val_loss /= FLOAT(val_num_batches)
            print("val loss", val_loss)

        # once in a while do model inference to prgenerated INT32 text
        if step > 0 and step % 20 == 0:
            # fill up gen_tokens with the EOT token, which kicks off the generation
            for i in range(B * T):
                gen_tokens[unsafe_offset=i] = INT(tokenizer.eot_token)
            # now sample from the model autoregressively
            print("generating:\n---")
            for t in range(1, gen_max_length):
                # note that inference is very wasteful here because for each token
                # we re-calculate the forward pass for all of (B,T) positions from scratch
                # but the inference here is just for sanity checking anyway
                # and we can maybe optimize a bit more later, with careful tests
                model.forward(gen_tokens, None, B, T)
                # furthermore, below we're only using b=0 (i.e. the first row) of all B rows
                # we're in principle running B "inference streams" in parallel here
                # but only using position 0
                # get the Vp-dimensional vector probs[0, t-1, :]
                var probs = model.acts.value().probs.unsafe_offset(
                    (t - 1) * model.config.padded_vocab_size
                )
                var coin: FLOAT = random_f32(rng_state).cast[dtype]()
                var next_token: Int = sample_mult(
                    probs, model.config.vocab_size, coin
                )
                gen_tokens[unsafe_offset=t] = INT(next_token)
                # print the generated token, either using the Tokenizer or a fallback
                if tokenizer.init_ok:
                    var token_str: String = tokenizer.decode(next_token)
                    tokenizer.safe_printf(token_str)

                else:
                    # fall back to printing the token id
                    print(next_token, end=" ")

            print("\n---")

        # do a training step

        var start_time = perf_counter_ns()

        train_loader.next_batch()
        model.forward(train_loader.inputs, train_loader.targets, B, T)
        model.zero_grad()
        model.backward()
        model.update(1e-4, 0.9, 0.999, 1e-8, 0.0, step + 1)

        var elapsed_time_ms = (
            Float64(perf_counter_ns() - start_time) / 1_000_000.0
        )

        elapsed_time_ms_total += elapsed_time_ms

        var tokens_per_second = Float64(B * T) * 1000.0 / elapsed_time_ms

        print(
            t"step {step}: train loss {model.mean_loss} (took"
            t" {Int(elapsed_time_ms)} ms, average:"
            t" {Int(elapsed_time_ms_total / Float64(step + 1))} ms,"
            t" {Int(tokens_per_second)} tok/s)"
        )
