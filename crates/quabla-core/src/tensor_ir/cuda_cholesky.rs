use super::super::CholeskyAdKind;

pub(super) fn scratch_lanes(kind: CholeskyAdKind) -> usize {
    let lanes = match kind {
        CholeskyAdKind::Vjp => 1,
        CholeskyAdKind::Mixed => 4,
        _ => 2,
    };
    lanes
        * match kind {
            CholeskyAdKind::Vjp => 2,
            CholeskyAdKind::VjpJvp => 3,
            _ => 1,
        }
}

pub(super) fn primal_source(function: &str, n: usize) -> String {
    format!(
        r#"extern "C" __global__ void {function}(const float* input, float* out, unsigned long long count) {{
    const unsigned long long offset = (unsigned long long)blockIdx.x * {n}ULL * {n}ULL;
    input += offset; out += offset; count = {n}ULL * {n}ULL;
    for (unsigned long long i = threadIdx.x; i < count; i += blockDim.x) out[i] = 0.0f;
    __syncthreads();
    for (unsigned long long column = 0; column < {n}ULL; ++column) {{
        if (threadIdx.x == 0U) {{
            float reduced = input[column * {n}ULL + column];
            for (unsigned long long k = 0; k < column; ++k) reduced = __fsub_rn(reduced, __fmul_rn(out[column * {n}ULL + k], out[column * {n}ULL + k]));
            out[column * {n}ULL + column] = sqrtf(reduced);
        }}
        __syncthreads();
        for (unsigned long long row = column + 1 + threadIdx.x; row < {n}ULL; row += blockDim.x) {{
            float reduced = input[row * {n}ULL + column];
            for (unsigned long long k = 0; k < column; ++k) reduced = __fsub_rn(reduced, __fmul_rn(out[row * {n}ULL + k], out[column * {n}ULL + k]));
            out[row * {n}ULL + column] = __fdiv_rn(reduced, out[column * {n}ULL + column]);
        }}
        __syncthreads();
    }}
    // A pivot that is not positive (or NaN) fails the factorization: as JAX's
    // `potrf` lowering, the whole lower triangle becomes NaN.
    __shared__ int failed;
    if (threadIdx.x == 0U) {{
        int bad = 0;
        for (unsigned long long k = 0; k < {n}ULL; ++k) if (!(out[k * {n}ULL + k] > 0.0f)) bad = 1;
        failed = bad;
    }}
    __syncthreads();
    if (failed) for (unsigned long long i = threadIdx.x; i < count; i += blockDim.x) if (i / {n}ULL >= i % {n}ULL) out[i] = __int_as_float(0x7fc00000);
}}
"#
    )
}

pub(super) fn ad_source(function: &str, n: usize, kind: CholeskyAdKind) -> String {
    let first = kind != CholeskyAdKind::Vjp;
    let mixed = kind == CholeskyAdKind::Mixed;
    let reverse = matches!(kind, CholeskyAdKind::Vjp | CholeskyAdKind::VjpJvp);
    let prefix = format!("{function}_helpers");
    let fields = if mixed {
        "float v,d,e,h;"
    } else if first {
        "float v,d;"
    } else {
        "float v;"
    };
    let lanes = if mixed {
        4
    } else if first {
        2
    } else {
        1
    };
    // `sizeof(float)` rather than 4: a `float64` plan retypes the Jet to `double`.
    let mut source = format!("namespace {prefix} {{\nstruct Jet {{ {fields} }};\nstatic_assert(sizeof(Jet)=={lanes}U*sizeof(float), \"Jet layout\");\n");
    source.push_str("__device__ float addf(float a,float b){return __fadd_rn(a,b);}\n__device__ float mulf(float a,float b){return __fmul_rn(a,b);}\n__device__ float subf(float a,float b){return __fsub_rn(a,b);}\n__device__ float divf(float a,float b){return __fdiv_rn(a,b);}\n");
    source.push_str("__device__ Jet add(Jet a,Jet b){Jet c;c.v=addf(a.v,b.v);");
    if first {
        source.push_str("c.d=addf(a.d,b.d);");
    }
    if mixed {
        source.push_str("c.e=addf(a.e,b.e);c.h=addf(a.h,b.h);");
    }
    source.push_str("return c;}\n__device__ Jet neg(Jet a){a.v=-a.v;");
    if first {
        source.push_str("a.d=-a.d;");
    }
    if mixed {
        source.push_str("a.e=-a.e;a.h=-a.h;");
    }
    source.push_str("return a;}\n__device__ Jet sub(Jet a,Jet b){return add(a,neg(b));}\n__device__ Jet mul(Jet a,Jet b){Jet c;c.v=mulf(a.v,b.v);");
    if first {
        source.push_str("c.d=addf(mulf(a.d,b.v),mulf(a.v,b.d));");
    }
    if mixed {
        source.push_str("c.e=addf(mulf(a.e,b.v),mulf(a.v,b.e));c.h=addf(addf(mulf(a.h,b.v),mulf(a.d,b.e)),addf(mulf(a.e,b.d),mulf(a.v,b.h)));");
    }
    // The IR's division rules: each tangent is a residual over the pivot,
    // so no power of the pivot can overflow or underflow.
    source.push_str("return c;}\n__device__ Jet divide(Jet a,Jet b){Jet c;c.v=divf(a.v,b.v);");
    if first {
        source.push_str("c.d=divf(subf(a.d,mulf(c.v,b.d)),b.v);");
    }
    if mixed {
        source.push_str("c.e=divf(subf(a.e,mulf(c.v,b.e)),b.v);c.h=divf(subf(subf(subf(a.h,mulf(c.d,b.e)),mulf(c.e,b.d)),mulf(c.v,b.h)),b.v);");
    }
    source.push_str("return c;}\n__device__ float derivative(float x,int order){if(x==0.0f)return 0.0f;if(x<0.0f)return __int_as_float(0x7fc00000);float coefficient=1.0f;for(int i=0;i<order;++i)coefficient=mulf(coefficient,0.5f-(float)i);return mulf(coefficient,powf(x,0.5f-(float)order));}\n__device__ Jet root(Jet a,int order){Jet c;c.v=order==0?sqrtf(a.v):derivative(a.v,order);");
    if first {
        source.push_str("c.d=mulf(a.d,derivative(a.v,order+1));");
    }
    if mixed {
        source.push_str("c.e=mulf(a.e,derivative(a.v,order+1));c.h=addf(mulf(a.h,derivative(a.v,order+1)),mulf(a.d,mulf(a.e,derivative(a.v,order+2))));");
    }
    source.push_str("return c;}\n}\n");
    let parameters = if matches!(kind, CholeskyAdKind::Jvp | CholeskyAdKind::Vjp) {
        "const float* input,const float* other"
    } else {
        "const float* input,const float* other,const float* third,const float* fourth"
    };
    source.push_str(&format!("extern \"C\" __global__ void {function}({parameters},float* out,float* scratch){{\nusing namespace {prefix};\nconst unsigned long long n={n}ULL,count=n*n,tid=threadIdx.x,stride=blockDim.x;\nJet* values=(Jet*)scratch;\n"));
    // Every block owns one independent leading-batch matrix and its Jet tape.
    source.push_str(&format!("unsigned long long batch_offset=(unsigned long long)blockIdx.x*count;input+=batch_offset;other+=batch_offset;out+=batch_offset;values+=(unsigned long long)blockIdx.x*count*{};\n", match kind { CholeskyAdKind::Vjp => 2, CholeskyAdKind::VjpJvp => 3, _ => 1 }));
    if !matches!(kind, CholeskyAdKind::Jvp | CholeskyAdKind::Vjp) {
        source.push_str("third+=batch_offset;fourth+=batch_offset;\n");
    }
    if reverse {
        source.push_str("Jet* residuals=values+count;\n");
        // Descending reverse traversal never revisits a consumed cotangent.
        // Reuse the F32 VJP output as that cotangent's final gradient storage.
        source.push_str(if kind == CholeskyAdKind::Vjp {
            "Jet* cotangents=(Jet*)out;\n"
        } else {
            "Jet* cotangents=residuals+count;\n"
        });
    }
    // Same-index init keeps the F32 VJP's aliased out/cotangent writes ordered.
    source.push_str("for(unsigned long long i=tid;i<count;i+=stride){values[i]=Jet{};out[i]=0.0f;");
    if reverse {
        let upstream = if kind == CholeskyAdKind::Vjp {
            "(i%n<=i/n?other[i]:0.0f)"
        } else {
            "third[i]"
        };
        source.push_str(&format!(
            "cotangents[i]=Jet{{}};cotangents[i].v={upstream};"
        ));
        if first {
            source.push_str("cotangents[i].d=fourth[i];");
        }
    }
    source.push_str("}\n__syncthreads();\n");
    // Column-parallel forward sweep, as in the primal kernel: every entry keeps
    // the sequential k-ascending reduction, so each Jet is bitwise unchanged.
    let mut entry = String::from("Jet reduced{};reduced.v=input[i];");
    if first {
        entry.push_str("reduced.d=other[i];");
    }
    if mixed {
        entry.push_str("reduced.e=third[i];reduced.h=fourth[i];");
    }
    entry.push_str("for(unsigned long long k=0;k<col;++k)reduced=sub(reduced,mul(values[row*n+k],values[col*n+k]));");
    if reverse {
        entry.push_str("residuals[i]=reduced;");
    }
    let store = if reverse {
        ""
    } else if mixed {
        "out[i]=values[i].h;"
    } else {
        "out[i]=values[i].d;"
    };
    source.push_str(&format!("for(unsigned long long col=0;col<n;++col){{\nif(tid==0U){{unsigned long long row=col,i=row*n+col;{entry}values[i]=root(reduced,0);{store}}}\n__syncthreads();\nfor(unsigned long long row=col+1+tid;row<n;row+=stride){{unsigned long long i=row*n+col;{entry}values[i]=divide(reduced,values[col*n+col]);{store}}}\n__syncthreads();\n}}\n"));
    if reverse {
        let output = if first {
            "out[i]=reduced.d;"
        } else {
            "out[i]=reduced.v;"
        };
        // Column-descending reverse sweep. Accumulator cot[a,b] receives, in
        // the sequential row-descending traversal, the right adds of entries
        // (r,a) for r descending, the diagonal's two adds, then the left adds
        // of entries (a,c) for c descending; phases B and C at column a and
        // phase A at the later columns c reproduce exactly that add order.
        source.push_str("__shared__ Jet shared_reduced;\nfor(unsigned long long jj=n;jj>0;--jj){\nconst unsigned long long j=jj-1,diagonal=j*n+j;\n");
        // Phase A: below-diagonal entries of column j are independent rows.
        // Stash reduced and the diagonal contribution for phase B.
        source.push_str(&format!("for(unsigned long long r=j+1+tid;r<n;r+=stride){{unsigned long long i=r*n+j;Jet upstream=cotangents[i];Jet reduced=divide(upstream,values[diagonal]);Jet contribution=neg(mul(reduced,divide(residuals[i],values[diagonal])));{output}for(unsigned long long k=j;k>0;--k){{unsigned long long inner=k-1;cotangents[r*n+inner]=add(cotangents[r*n+inner],mul(neg(reduced),values[j*n+inner]));}}cotangents[i]=reduced;residuals[i]=contribution;}}\n__syncthreads();\n"));
        // Phase B: row j gathers the right adds and the diagonal contributions.
        source.push_str("for(unsigned long long t=tid;t<=j;t+=stride){if(t<j){Jet acc=cotangents[j*n+t];for(unsigned long long r=n-1;r>j;--r)acc=add(acc,mul(neg(cotangents[r*n+j]),values[r*n+t]));cotangents[j*n+t]=acc;}else{Jet acc=cotangents[diagonal];for(unsigned long long r=n-1;r>j;--r)acc=add(acc,residuals[r*n+j]);cotangents[diagonal]=acc;}}\n__syncthreads();\n");
        // Phase C: the diagonal entry, then its left and right adds into row j.
        let diagonal_output = if first {
            "out[diagonal]=reduced.d;"
        } else {
            "out[diagonal]=reduced.v;"
        };
        source.push_str(&format!("if(tid==0U){{Jet reduced=mul(cotangents[diagonal],root(residuals[diagonal],1));{diagonal_output}shared_reduced=reduced;}}\n__syncthreads();\nfor(unsigned long long k=tid;k<j;k+=stride){{Jet product=neg(shared_reduced);cotangents[j*n+k]=add(cotangents[j*n+k],mul(product,values[j*n+k]));cotangents[j*n+k]=add(cotangents[j*n+k],mul(product,values[j*n+k]));}}\n__syncthreads();\n}}\n"));
    }
    // The primal's failure rule (see `fail_to_nan`): a failed factor makes the
    // lower triangle of every derivative NaN, as JAX. Both sweeps end with
    // `__syncthreads()`, so the factor jets and the outputs are complete here.
    source.push_str("int failed=0;for(unsigned long long k=0;k<n;++k)if(!(values[k*n+k].v>0.0f))failed=1;\nif(failed)for(unsigned long long i=tid;i<count;i+=stride)if(i/n>=i%n)out[i]=__int_as_float(0x7fc00000);\n}\n");
    source
}
