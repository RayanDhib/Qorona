// Kernels of the Apple GPU tier of the Q-perp volume build. Single precision, one seed for each
// GPU thread.
//
// The method is that of the CPU kernels: DOPRI5 with PI step control under a step ceiling; the
// null, stall and sharp-turn guards; the colatitude edges; the foot from the dense output; the
// Keys cubic interpolation of the field and of the boundary maps.
//
//   boundary_maps  log10 Q-perp of the field line through each boundary seed
//   paint_lines    the two feet of each line, its value from the maps, the voxels that it crosses
//   voxel_means    the mean of each voxel and the sign of its polarity sum
//
// The loader replaces the marker line below with the tableau of the integrator, the constants of
// the step controller, the numerical floors, the end codes, the ghost width and the Params block.
#include <metal_stdlib>
using namespace metal;

//@GENERATED@

constant float PI = 3.141592653589793f;
constant float TWO_PI = 6.283185307179586f;
// Bisection steps for the foot. More steps cannot move a single-precision root.
constant int FOOT_BISECTIONS = 30;

// ---------------------------------------------------------------------------------------------
// Grid geometry

// One radial spacing law: 0 logarithmic, 1 power law, 2 uniform. The nodes are uniform in the
// parameter u, with u = 0 on the inner sphere and u = 1 on the outer sphere.
struct RadialLaw {
    int code;
    float r_inner;
    float exponent;
    float inner_root;  // r_inner^(1/exponent), for the power law
    float span;        // the denominator of u
    float nodes;       // node count minus one
};

static RadialLaw make_law(int code, float r_inner, float r_outer, float exponent, int n_r) {
    RadialLaw law;
    law.code = code;
    law.r_inner = r_inner;
    law.exponent = exponent;
    law.inner_root = 0.0f;
    law.nodes = float(n_r - 1);
    if (code == 0) {
        law.span = log(r_outer / r_inner);
    } else if (code == 1) {
        law.inner_root = pow(r_inner, 1.0f / exponent);
        law.span = pow(r_outer, 1.0f / exponent) - law.inner_root;
    } else {
        law.span = r_outer - r_inner;
    }
    return law;
}

static inline float radial_parameter(const RadialLaw law, float r) {
    if (law.code == 0) {
        return log(r / law.r_inner) / law.span;
    }
    if (law.code == 1) {
        return (pow(r, 1.0f / law.exponent) - law.inner_root) / law.span;
    }
    return (r - law.r_inner) / law.span;
}

// dr/du at radius r.
static inline float radial_derivative(const RadialLaw law, float r) {
    if (law.code == 0) {
        return r * law.span;
    }
    if (law.code == 1) {
        float root = pow(r, 1.0f / law.exponent);
        return law.exponent * pow(root, law.exponent - 1.0f) * law.span;
    }
    return law.span;
}

// The smallest cell extent of a grid at radius r: the radial node spacing or the meridional arc.
// The azimuthal arc counts as no less than the meridional arc, so it is never the smallest.
static inline float cell_extent(const RadialLaw law, float theta_step, float r) {
    return min(radial_derivative(law, r) / law.nodes, r * theta_step);
}

// ---------------------------------------------------------------------------------------------
// Field

struct FieldGeometry {
    int kind;          // 0 gridded, 1 analytic dipole
    int theta_stride;  // padded node count in colatitude
    int phi_stride;    // padded node count in azimuth
    float phi_period;  // node count in azimuth
    float radial_max;  // largest radial index at which the stencil stays in the padded array
    float theta_step;
    float phi_step;
    float moment;
    float background;
    float char_const;
    RadialLaw law;
};

struct Control {
    float rtol;
    float cfl;
    float r_inner;
    float r_outer;
    float cos_min;
    float cos_max;
    float turn_cos;
    float turn_radius;
    float weak_threshold;
    int max_steps;
    int max_reversals;
    int turn_min;
};

static FieldGeometry make_field(constant Params& P) {
    FieldGeometry g;
    g.kind = P.field_kind;
    g.theta_stride = P.n_theta + 2 * GHOST;
    g.phi_stride = P.n_phi + 2 * GHOST;
    g.phi_period = float(P.n_phi);
    g.radial_max = float(P.n_r + 2 * GHOST - 3);
    g.theta_step = PI / float(P.n_theta);
    g.phi_step = TWO_PI / float(P.n_phi);
    g.moment = P.moment;
    g.background = P.background;
    g.char_const = P.char_const;
    g.law = make_law(P.spacing, P.r_inner, P.r_outer, P.exponent, P.n_r);
    return g;
}

static Control make_control(constant Params& P) {
    Control c;
    c.rtol = P.rtol;
    c.cfl = P.cfl;
    c.r_inner = P.r_inner;
    c.r_outer = P.r_outer;
    c.cos_min = P.cos_theta_min;
    c.cos_max = P.cos_theta_max;
    c.turn_cos = P.turn_cos;
    c.turn_radius = P.turn_radius;
    c.weak_threshold = P.weak_threshold;
    c.max_steps = P.max_steps;
    c.max_reversals = P.max_reversals;
    c.turn_min = P.turn_min;
    return c;
}

static inline float4 keys(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return float4(-0.5f * t3 + t2 - 0.5f * t,
                  1.5f * t3 - 2.5f * t2 + 1.0f,
                  -1.5f * t3 + 2.0f * t2 + 0.5f * t,
                  0.5f * t3 - 0.5f * t2);
}

static inline float4 keys_derivative(float t) {
    float t2 = t * t;
    return float4(-1.5f * t2 + 2.0f * t - 0.5f,
                  4.5f * t2 - 5.0f * t,
                  -4.5f * t2 + 4.0f * t + 0.5f,
                  1.5f * t2 - t);
}

// The right-hand side of the unit-field equations at one point.
struct Derivative {
    float3 x;    // direction * B / |B|
    float3 u;    // derivative of the first deviation vector (zero without transport)
    float3 v;    // derivative of the second deviation vector (zero without transport)
    float3 b;    // B
    float bmag;  // |B|
};

// At a point with |B| = 0 the result is not finite. The null guard of the integrator reads that.
static Derivative evaluate(const device packed_float3* nodes, const FieldGeometry g, float3 pos,
                           float3 u, float3 v, float direction, bool transport) {
    float3 value = float3(0.0f);
    // The columns of the Jacobian of B: dB/dx, dB/dy, dB/dz.
    float3 dbx = float3(0.0f);
    float3 dby = float3(0.0f);
    float3 dbz = float3(0.0f);

    if (g.kind == 1) {
        // B = m (3 z x / r^5 - z_hat / r^3) + B0 z_hat.
        float r2 = dot(pos, pos);
        float r3_inv = 1.0f / (r2 * sqrt(r2));
        float r5_inv = r3_inv / r2;
        float coef = 3.0f * pos.z * r5_inv;
        value = g.moment * float3(coef * pos.x, coef * pos.y, coef * pos.z - r3_inv);
        value.z += g.background;
        if (transport) {
            float c1 = 3.0f * g.moment * r5_inv;
            float c2 = 15.0f * g.moment * pos.z * (r5_inv / r2);
            dbx = c1 * float3(pos.z, 0.0f, pos.x) - c2 * pos.x * pos;
            dby = c1 * float3(0.0f, pos.z, pos.y) - c2 * pos.y * pos;
            dbz = c1 * float3(pos.x, pos.y, 3.0f * pos.z) - c2 * pos.z * pos;
        }
    } else {
        // A position that is not finite has no stencil. Its result is not finite either, and the
        // null guard of the integrator reads that.
        if (!all(isfinite(pos))) {
            Derivative none;
            none.x = float3(NAN);
            none.u = float3(NAN);
            none.v = float3(NAN);
            none.b = float3(NAN);
            none.bmag = NAN;
            return none;
        }
        float cyl2 = pos.x * pos.x + pos.y * pos.y;
        float cyl = sqrt(cyl2);
        float r2 = cyl2 + pos.z * pos.z;
        float r = sqrt(r2);
        float theta = atan2(cyl, pos.z);
        float phi = atan2(pos.y, pos.x);
        if (phi < 0.0f) {
            phi += TWO_PI;
        }
        float c0 = radial_parameter(g.law, r) * g.law.nodes + float(GHOST);
        float c1 = theta / g.theta_step - 0.5f + float(GHOST);
        float c2 = phi / g.phi_step + float(GHOST);
        // An integration stage can leave the shell. The radial index stays in the range of the
        // stencil, so such a stage reads the extrapolated edge.
        c0 = clamp(c0, 1.0f, g.radial_max);
        // Rounding can put the azimuth at the end of the period. That point is the start.
        if (c2 >= g.phi_period + float(GHOST)) {
            c2 -= g.phi_period;
        }
        float f0 = floor(c0);
        float f1 = floor(c1);
        float f2 = floor(c2);
        int i0 = int(f0);
        int i1 = int(f1);
        int i2 = int(f2);
        float4 wx = keys(c0 - f0);
        float4 wy = keys(c1 - f1);
        float4 wz = keys(c2 - f2);

        if (transport) {
            float3 g0 = float3(0.0f);
            float3 g1 = float3(0.0f);
            float3 g2 = float3(0.0f);
            float4 dwx = keys_derivative(c0 - f0);
            float4 dwy = keys_derivative(c1 - f1);
            float4 dwz = keys_derivative(c2 - f2);
            for (int a = 0; a < 4; a++) {
                float3 sv = float3(0.0f);
                float3 sy = float3(0.0f);
                float3 sz = float3(0.0f);
                for (int b = 0; b < 4; b++) {
                    int row = ((i0 + a - 1) * g.theta_stride + (i1 + b - 1)) * g.phi_stride
                            + (i2 - 1);
                    float3 t0 = float3(nodes[row]);
                    float3 t1 = float3(nodes[row + 1]);
                    float3 t2 = float3(nodes[row + 2]);
                    float3 t3 = float3(nodes[row + 3]);
                    float3 cv = wz.x * t0 + wz.y * t1 + wz.z * t2 + wz.w * t3;
                    float3 cd = dwz.x * t0 + dwz.y * t1 + dwz.z * t2 + dwz.w * t3;
                    sv += wy[b] * cv;
                    sy += dwy[b] * cv;
                    sz += wy[b] * cd;
                }
                value += wx[a] * sv;
                g0 += dwx[a] * sv;
                g1 += wx[a] * sy;
                g2 += wx[a] * sz;
            }
            // From the gradient in index space to the Cartesian Jacobian, with the exact
            // derivatives of (r, theta, phi). On the polar axis the result is not finite.
            float dr = g.law.nodes / radial_derivative(g.law, r);
            float dt = 1.0f / g.theta_step;
            float dp = 1.0f / g.phi_step;
            float j00 = pos.x / r;
            float j01 = pos.y / r;
            float j02 = pos.z / r;
            float j10 = pos.x * pos.z / (r2 * cyl);
            float j11 = pos.y * pos.z / (r2 * cyl);
            float j12 = -cyl / r2;
            float j20 = -pos.y / cyl2;
            float j21 = pos.x / cyl2;
            float3 a0 = g0 * dr;
            float3 a1 = g1 * dt;
            float3 a2 = g2 * dp;
            dbx = a0 * j00 + a1 * j10 + a2 * j20;
            dby = a0 * j01 + a1 * j11 + a2 * j21;
            dbz = a0 * j02 + a1 * j12;
        } else {
            for (int a = 0; a < 4; a++) {
                float3 sv = float3(0.0f);
                for (int b = 0; b < 4; b++) {
                    int row = ((i0 + a - 1) * g.theta_stride + (i1 + b - 1)) * g.phi_stride
                            + (i2 - 1);
                    float3 cv = wz.x * float3(nodes[row]) + wz.y * float3(nodes[row + 1])
                              + wz.z * float3(nodes[row + 2]) + wz.w * float3(nodes[row + 3]);
                    sv += wy[b] * cv;
                }
                value += wx[a] * sv;
            }
        }
    }

    Derivative out;
    float bmag = length(value);
    float inv = 1.0f / bmag;
    float3 bh = value * inv;
    out.x = direction * bh;
    out.u = float3(0.0f);
    out.v = float3(0.0f);
    out.b = value;
    out.bmag = bmag;
    if (transport) {
        // The gradient of the unit field, (I - bh bh^T) grad(B) / |B|, applied to u and to v.
        float3 hx = (dbx - bh * dot(bh, dbx)) * inv;
        float3 hy = (dby - bh * dot(bh, dby)) * inv;
        float3 hz = (dbz - bh * dot(bh, dbz)) * inv;
        out.u = direction * (hx * u.x + hy * u.y + hz * u.z);
        out.v = direction * (hx * v.x + hy * v.y + hz * v.z);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Integrator

// The largest step at a radius: the cfl fraction of the local cell of the field.
static inline float step_ceiling(const FieldGeometry g, const Control c, float radius) {
    if (g.kind == 1) {
        return c.cfl * g.char_const;
    }
    return c.cfl * cell_extent(g.law, g.theta_step, radius);
}

// Whether a point of radius r is beyond a colatitude edge of the domain.
static inline bool outside_band(const Control c, float z, float r) {
    return z > r * c.cos_min || z < r * c.cos_max;
}

// The squared radius of the dense-output position at the fraction th of a step, minus tsq.
static inline float foot_gap(float3 x0, float step, float3 c0, float3 c1, float3 c2, float3 c3,
                             float th, float tsq) {
    float th2 = th * th;
    float th3 = th2 * th;
    float th4 = th3 * th;
    float3 p = x0 + step * (th * c0 + th2 * c1 + th3 * c2 + th4 * c3);
    return dot(p, p) - tsq;
}

// The fraction of a step at which the dense-output position meets the sphere of radius target.
static inline float foot_fraction(float3 x, float h, float3 c0, float3 c1, float3 c2, float3 c3,
                                  float target, bool outer) {
    float tsq = target * target;
    float start = foot_gap(x, h, c0, c1, c2, c3, 0.0f, tsq);
    // Single precision can put a boundary seed on its sphere or beyond it. The foot of the
    // half-line that leaves at once is then the start of the step.
    if (outer ? (start >= 0.0f) : (start <= 0.0f)) {
        return 0.0f;
    }
    float low = 0.0f;
    float high = 1.0f;
    bool sign_low = start > 0.0f;
    for (int b = 0; b < FOOT_BISECTIONS; b++) {
        float mid = 0.5f * (low + high);
        bool s = foot_gap(x, h, c0, c1, c2, c3, mid, tsq) > 0.0f;
        if (s == sign_low) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return 0.5f * (low + high);
}

// The sum of the squares of the three scaled error components of one vector of the state.
static inline float scaled_square(float3 err, float3 a, float3 b, float atol, float rtol) {
    float3 scale = atol + rtol * max(abs(a), abs(b));
    float3 e = err / scale;
    return dot(e, e);
}

// The step factor of the controller before the memory term and the limits.
static inline float step_factor(float err) {
    if (!isfinite(err)) {
        return 0.0f;
    }
    if (err == 0.0f) {
        return INFINITY;
    }
    return SAFETY * pow(err, NEG_ALPHA);
}

// ---------------------------------------------------------------------------------------------
// Pass 1: boundary maps

struct TransportEnd {
    float3 foot;
    float3 u;
    float3 v;
    float3 b;
    int code;
};

// One half-line with the transport of the two deviation vectors.
static TransportEnd transport_half(const device packed_float3* nodes, const FieldGeometry g,
                                   const Control c, float3 x, float3 u, float3 v,
                                   float direction) {
    TransportEnd out;
    out.foot = float3(NAN);
    out.u = float3(NAN);
    out.v = float3(NAN);
    out.b = float3(NAN);
    out.code = END_MAX_STEPS;

    float radius = length(x);
    if (outside_band(c, x.z, radius)) {
        out.code = END_LATERAL;
        return out;
    }
    float3 kx[7];
    float3 ku[7];
    float3 kv[7];
    Derivative d = evaluate(nodes, g, x, u, v, direction, true);
    float3 dx = d.x;
    float3 du = d.u;
    float3 dv = d.v;
    float step = step_ceiling(g, c, radius);
    float err_prev = ERR_FLOOR;
    bool rejected_last = false;
    int n_reversals = 0;
    int n_turns = 0;

    for (int it = 0; it < c.max_steps; it++) {
        if (!(all(isfinite(dx)) && all(isfinite(du)) && all(isfinite(dv)))) {
            out.code = END_NULL;
            break;
        }
        float ceiling = step_ceiling(g, c, radius);
        float h = (step >= ceiling) ? ceiling : step;
        kx[0] = dx;
        ku[0] = du;
        kv[0] = dv;
        for (int stage = 1; stage < 6; stage++) {
            float3 ix = float3(0.0f);
            float3 iu = float3(0.0f);
            float3 iv = float3(0.0f);
            for (int j = 0; j < stage; j++) {
                float a = RK_A[stage * 6 + j];
                ix += a * kx[j];
                iu += a * ku[j];
                iv += a * kv[j];
            }
            Derivative ds = evaluate(nodes, g, x + h * ix, u + h * iu, v + h * iv, direction, true);
            kx[stage] = ds.x;
            ku[stage] = ds.u;
            kv[stage] = ds.v;
        }
        float3 ax = float3(0.0f);
        float3 au = float3(0.0f);
        float3 av = float3(0.0f);
        for (int j = 0; j < 6; j++) {
            float b = RK_B[j];
            ax += b * kx[j];
            au += b * ku[j];
            av += b * kv[j];
        }
        float3 nx = x + h * ax;
        float3 nu = u + h * au;
        float3 nv = v + h * av;
        Derivative dn = evaluate(nodes, g, nx, nu, nv, direction, true);
        kx[6] = dn.x;
        ku[6] = dn.u;
        kv[6] = dn.v;
        float3 ex = float3(0.0f);
        float3 eu = float3(0.0f);
        float3 ev = float3(0.0f);
        for (int j = 0; j < 7; j++) {
            float e = RK_E[j];
            ex += e * kx[j];
            eu += e * ku[j];
            ev += e * kv[j];
        }
        float sq = scaled_square(h * ex, x, nx, ATOL_POS, c.rtol)
                 + scaled_square(h * eu, u, nu, ATOL_DEV, c.rtol)
                 + scaled_square(h * ev, v, nv, ATOL_DEV, c.rtol);
        float err = sqrt(sq / 9.0f);
        if (!isfinite(err)) {
            err = INFINITY;
        }
        float new_radius = length(nx);
        bool crossed_outer = new_radius >= c.r_outer;
        bool crossed = crossed_outer || new_radius <= c.r_inner;
        float base = step_factor(err);
        if (err <= 1.0f) {
            if (crossed) {
                float3 cx[4];
                float3 cu[4];
                float3 cv[4];
                for (int p = 0; p < 4; p++) {
                    float3 sx = float3(0.0f);
                    float3 su = float3(0.0f);
                    float3 sv = float3(0.0f);
                    for (int s = 0; s < 7; s++) {
                        float w = RK_P[s * 4 + p];
                        sx += w * kx[s];
                        su += w * ku[s];
                        sv += w * kv[s];
                    }
                    cx[p] = sx;
                    cu[p] = su;
                    cv[p] = sv;
                }
                float th = foot_fraction(x, h, cx[0], cx[1], cx[2], cx[3],
                                         crossed_outer ? c.r_outer : c.r_inner, crossed_outer);
                float th2 = th * th;
                float th3 = th2 * th;
                float th4 = th3 * th;
                float3 foot = x + h * (th * cx[0] + th2 * cx[1] + th3 * cx[2] + th4 * cx[3]);
                if (outside_band(c, foot.z, length(foot))) {
                    out.code = END_LATERAL;
                    break;
                }
                out.foot = foot;
                out.u = u + h * (th * cu[0] + th2 * cu[1] + th3 * cu[2] + th4 * cu[3]);
                out.v = v + h * (th * cv[0] + th2 * cv[1] + th3 * cv[2] + th4 * cv[3]);
                out.b = evaluate(nodes, g, out.foot, out.u, out.v, direction, false).b;
                out.code = crossed_outer ? END_OUTER : END_INNER;
                break;
            }
            if (outside_band(c, nx.z, new_radius)) {
                out.code = END_LATERAL;
                break;
            }
            if (c.max_reversals > 0 || c.weak_threshold > 0.0f) {
                // The cosine of the turn of the unit field across the step.
                float turn = dot(dx, kx[6]);
                // Sharp-turn guard. It comes before the stall count when a step trips both.
                if (c.weak_threshold > 0.0f && turn < c.turn_cos && new_radius > c.turn_radius) {
                    if (dn.bmag < c.weak_threshold) {
                        n_turns += 1;
                        if (n_turns >= c.turn_min) {
                            out.code = END_DEFLECTED;
                            break;
                        }
                    }
                }
                // Stall guard: a turn of more than 90 degrees.
                if (c.max_reversals > 0 && turn < 0.0f) {
                    n_reversals += 1;
                    if (n_reversals >= c.max_reversals) {
                        out.code = END_STALLED;
                        break;
                    }
                }
            }
            float growth = base * pow(err_prev, BETA);
            // No growth in the step after a rejected step.
            float limit = rejected_last ? 1.0f : MAX_FACTOR;
            growth = clamp(growth, MIN_FACTOR, limit);
            x = nx;
            u = nu;
            v = nv;
            dx = kx[6];
            du = ku[6];
            dv = kv[6];
            radius = new_radius;
            err_prev = max(err, ERR_FLOOR);
            step = h * growth;
            rejected_last = false;
        } else {
            base = clamp(base, MIN_FACTOR, 1.0f);
            step = h * base;
            rejected_last = true;
            if (step < H_MIN_FRACTION * ceiling) {
                break;
            }
        }
    }
    return out;
}

// For each boundary seed: the field and the deviation basis at the seed, the transport along both
// half-lines, and log10 Q-perp from the two ends. NaN marks a line without two clean feet and a
// Q-perp that is not positive or not finite.
kernel void boundary_maps(constant Params& P [[buffer(0)]],
                          const device packed_float3* nodes [[buffer(1)]],
                          const device packed_float3* seeds [[buffer(2)]],
                          device float* maps [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    uint line = P.base + gid;
    FieldGeometry g = make_field(P);
    Control c = make_control(P);
    float3 x = float3(seeds[line]);
    float3 zero = float3(0.0f);
    Derivative seed_field = evaluate(nodes, g, x, zero, zero, 1.0f, false);
    float3 bh = seed_field.b / seed_field.bmag;
    // The deviation basis: the Cartesian axis least aligned with the field direction (the first
    // one of equal axes), made orthogonal to the field, and its cross product with the field.
    float3 ab = abs(bh);
    float3 axis = (ab.x <= ab.y && ab.x <= ab.z) ? float3(1.0f, 0.0f, 0.0f)
                : ((ab.y <= ab.z) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f));
    float3 u0 = axis - dot(axis, bh) * bh;
    u0 = u0 / length(u0);
    float3 v0 = cross(bh, u0);

    TransportEnd back = transport_half(nodes, g, c, x, u0, v0, -1.0f);
    TransportEnd fwd = transport_half(nodes, g, c, x, u0, v0, 1.0f);
    float log_q = NAN;
    if (back.code <= END_OUTER && fwd.code <= END_OUTER) {
        // Each deviation vector is projected onto the plane across the field at its foot. Q-perp
        // is the norm of the mapping between the two planes, scaled by the field strengths.
        float bmag_b = length(back.b);
        float bmag_f = length(fwd.b);
        float3 nb = back.b / bmag_b;
        float3 nf = fwd.b / bmag_f;
        float3 a_f = fwd.u - (dot(fwd.u, nf) / dot(fwd.b, nf)) * fwd.b;
        float3 b_f = fwd.v - (dot(fwd.v, nf) / dot(fwd.b, nf)) * fwd.b;
        float3 a_b = back.u - (dot(back.u, nb) / dot(back.b, nb)) * back.b;
        float3 b_b = back.v - (dot(back.v, nb) / dot(back.b, nb)) * back.b;
        float bracket = dot(a_f, a_f) * dot(b_b, b_b) + dot(a_b, a_b) * dot(b_f, b_f)
                      - 2.0f * dot(a_f, b_f) * dot(a_b, b_b);
        float q = (bmag_f * bmag_b) / (seed_field.bmag * seed_field.bmag) * bracket;
        if (isfinite(q) && q > 0.0f) {
            log_q = log10(q);
        }
    }
    maps[line] = log_q;
}

// ---------------------------------------------------------------------------------------------
// Pass 2: feet and paint

struct VolumeGeometry {
    int n_r;
    int n_theta;
    int n_phi;
    float theta_step;
    float phi_step;
    RadialLaw law;
};

// The flat index of the voxel that holds a point: (i_r n_theta + i_theta) n_phi + i_phi, with the
// azimuth wrapped and the other two indices held in range.
static inline int voxel_index(const VolumeGeometry vg, float3 p) {
    float cyl = sqrt(p.x * p.x + p.y * p.y);
    float r = sqrt(cyl * cyl + p.z * p.z);
    float theta = atan2(cyl, p.z);
    float phi = atan2(p.y, p.x);
    if (phi < 0.0f) {
        phi += TWO_PI;
    }
    float r_index = radial_parameter(vg.law, r) * vg.law.nodes;
    float theta_index = theta / vg.theta_step - 0.5f;
    float phi_index = phi / vg.phi_step;
    int i_r = clamp(int(floor(r_index)), 0, vg.n_r - 1);
    int i_theta = clamp(int(floor(theta_index)), 0, vg.n_theta - 1);
    int i_phi = int(floor(phi_index)) % vg.n_phi;
    if (i_phi < 0) {
        i_phi += vg.n_phi;
    }
    return (i_r * vg.n_theta + i_theta) * vg.n_phi + i_phi;
}

// Keys bicubic read of one boundary map at the angular position of p. The azimuth is periodic. A
// tap beyond a pole reads the cell at the same distance from that pole, half a turn away in
// azimuth. A NaN tap gives NaN.
static inline float map_value(const device float* map, int n_theta, int n_phi, float3 p) {
    float cyl = sqrt(p.x * p.x + p.y * p.y);
    float theta = atan2(cyl, p.z);
    float phi = atan2(p.y, p.x);
    if (phi < 0.0f) {
        phi += TWO_PI;
    }
    float theta_index = theta / (PI / float(n_theta)) - 0.5f;
    float phi_index = phi / (TWO_PI / float(n_phi));
    float ft = floor(theta_index);
    float fp = floor(phi_index);
    float4 wt = keys(theta_index - ft);
    float4 wp = keys(phi_index - fp);
    int it = int(ft);
    int ip = int(fp);
    int half_turn = n_phi / 2;
    float total = 0.0f;
    for (int a = 0; a < 4; a++) {
        int row = it + a - 1;
        int shift = 0;
        if (row < 0) {
            row = -1 - row;
            shift = half_turn;
        } else if (row >= n_theta) {
            row = 2 * n_theta - 1 - row;
            shift = half_turn;
        }
        float partial = 0.0f;
        for (int b = 0; b < 4; b++) {
            int col = (ip + b - 1 - shift) % n_phi;
            if (col < 0) {
                col += n_phi;
            }
            partial += wp[b] * map[row * n_phi + col];
        }
        total += wt[a] * partial;
    }
    return total;
}

// Adds a value to a float that other GPU threads add to at the same time.
static inline void add_float(device atomic_uint* cell, float value) {
    uint expected = atomic_load_explicit(cell, memory_order_relaxed);
    while (true) {
        uint desired = as_type<uint>(as_type<float>(expected) + value);
        if (atomic_compare_exchange_weak_explicit(cell, &expected, desired, memory_order_relaxed,
                                                  memory_order_relaxed)) {
            break;
        }
    }
}

struct PaintEnd {
    float3 foot;
    int code;
    int deposits;
    bool overflow;
};

// One half-line, position only. Each accepted step is sampled at a pitch of paint_step times the
// smaller volume cell of its two ends, and each voxel that the samples enter goes to the run.
// After the run is full the trace goes on to the foot and records no more voxels.
static PaintEnd paint_half(const device packed_float3* nodes, const FieldGeometry g,
                           const Control c, const VolumeGeometry vg, float paint_step,
                           int max_deposits, device int* run, int deposits, bool overflow,
                           int last, float3 x, float direction) {
    PaintEnd out;
    out.foot = float3(NAN);
    out.code = END_MAX_STEPS;
    out.deposits = deposits;
    out.overflow = overflow;

    float radius = length(x);
    if (outside_band(c, x.z, radius)) {
        out.code = END_LATERAL;
        return out;
    }
    float3 zero = float3(0.0f);
    float3 kx[7];
    float3 dx = evaluate(nodes, g, x, zero, zero, direction, false).x;
    float step = step_ceiling(g, c, radius);
    float err_prev = ERR_FLOOR;
    bool rejected_last = false;
    int n_reversals = 0;
    int n_turns = 0;

    for (int it = 0; it < c.max_steps; it++) {
        if (!all(isfinite(dx))) {
            out.code = END_NULL;
            break;
        }
        float ceiling = step_ceiling(g, c, radius);
        float h = (step >= ceiling) ? ceiling : step;
        kx[0] = dx;
        for (int stage = 1; stage < 6; stage++) {
            float3 ix = float3(0.0f);
            for (int j = 0; j < stage; j++) {
                ix += RK_A[stage * 6 + j] * kx[j];
            }
            kx[stage] = evaluate(nodes, g, x + h * ix, zero, zero, direction, false).x;
        }
        float3 ax = float3(0.0f);
        for (int j = 0; j < 6; j++) {
            ax += RK_B[j] * kx[j];
        }
        float3 nx = x + h * ax;
        Derivative dn = evaluate(nodes, g, nx, zero, zero, direction, false);
        kx[6] = dn.x;
        float3 ex = float3(0.0f);
        for (int j = 0; j < 7; j++) {
            ex += RK_E[j] * kx[j];
        }
        float err = sqrt(scaled_square(h * ex, x, nx, ATOL_POS, c.rtol) / 3.0f);
        if (!isfinite(err)) {
            err = INFINITY;
        }
        float new_radius = length(nx);
        bool crossed_outer = new_radius >= c.r_outer;
        bool crossed = crossed_outer || new_radius <= c.r_inner;
        float base = step_factor(err);
        if (err <= 1.0f) {
            float3 cx[4];
            for (int p = 0; p < 4; p++) {
                float3 sx = float3(0.0f);
                for (int s = 0; s < 7; s++) {
                    sx += RK_P[s * 4 + p] * kx[s];
                }
                cx[p] = sx;
            }
            float theta_end = 1.0f;
            if (crossed) {
                theta_end = foot_fraction(x, h, cx[0], cx[1], cx[2], cx[3],
                                          crossed_outer ? c.r_outer : c.r_inner, crossed_outer);
            }
            float te2 = theta_end * theta_end;
            float3 pend = x + h * (theta_end * cx[0] + te2 * cx[1] + te2 * theta_end * cx[2]
                                   + te2 * te2 * cx[3]);
            float end_radius = length(pend);
            if (crossed ? outside_band(c, pend.z, end_radius)
                        : outside_band(c, nx.z, new_radius)) {
                out.code = END_LATERAL;
                break;
            }
            if (!out.overflow) {
                float extent = min(cell_extent(vg.law, vg.theta_step, radius),
                                   cell_extent(vg.law, vg.theta_step, end_radius));
                float pitch = paint_step * extent;
                float arc = theta_end * h;
                int n_sub = (pitch > 0.0f) ? int(arc / pitch) + 1 : 1;
                for (int j = 1; j <= n_sub; j++) {
                    float th = (float(j) / float(n_sub)) * theta_end;
                    float th2 = th * th;
                    float3 p = x + h * (th * cx[0] + th2 * cx[1] + th2 * th * cx[2]
                                        + th2 * th2 * cx[3]);
                    int flat = voxel_index(vg, p);
                    if (flat != last) {
                        if (out.deposits >= max_deposits) {
                            out.overflow = true;
                            break;
                        }
                        run[out.deposits] = flat;
                        out.deposits += 1;
                        last = flat;
                    }
                }
            }
            if (crossed) {
                out.foot = pend;
                out.code = crossed_outer ? END_OUTER : END_INNER;
                break;
            }
            if (c.max_reversals > 0 || c.weak_threshold > 0.0f) {
                float turn = dot(dx, kx[6]);
                if (c.weak_threshold > 0.0f && turn < c.turn_cos && new_radius > c.turn_radius) {
                    if (dn.bmag < c.weak_threshold) {
                        n_turns += 1;
                        if (n_turns >= c.turn_min) {
                            out.code = END_DEFLECTED;
                            break;
                        }
                    }
                }
                if (c.max_reversals > 0 && turn < 0.0f) {
                    n_reversals += 1;
                    if (n_reversals >= c.max_reversals) {
                        out.code = END_STALLED;
                        break;
                    }
                }
            }
            float growth = base * pow(err_prev, BETA);
            float limit = rejected_last ? 1.0f : MAX_FACTOR;
            growth = clamp(growth, MIN_FACTOR, limit);
            x = nx;
            dx = kx[6];
            radius = new_radius;
            err_prev = max(err, ERR_FLOOR);
            step = h * growth;
            rejected_last = false;
        } else {
            base = clamp(base, MIN_FACTOR, 1.0f);
            step = h * base;
            rejected_last = true;
            if (step < H_MIN_FRACTION * ceiling) {
                break;
            }
        }
    }
    return out;
}

// For each seed: one guarded trace of both half-lines that records the voxels of the line. A line
// with two clean feet gets its value, the mean of Q-perp read from the boundary maps at the two
// feet, and its polarity, from the sign of B.r at the inner feet. The kernel adds the value, a
// count of one and the signed value to each recorded voxel.
//
// line_info holds four bytes for each line: the end code of the backward half, the end code of
// the forward half, 1 if the voxel run was full, 1 if the line was painted.
kernel void paint_lines(constant Params& P [[buffer(0)]],
                        const device packed_float3* nodes [[buffer(1)]],
                        const device packed_float3* seeds [[buffer(2)]],
                        const device float* maps [[buffer(3)]],
                        device atomic_uint* sum_q [[buffer(4)]],
                        device atomic_uint* count [[buffer(5)]],
                        device atomic_uint* sum_pol [[buffer(6)]],
                        device uchar* line_info [[buffer(7)]],
                        device int* runs [[buffer(8)]],
                        uint gid [[thread_position_in_grid]]) {
    uint line = P.base + gid;
    FieldGeometry g = make_field(P);
    Control c = make_control(P);
    VolumeGeometry vg;
    vg.n_r = P.volume_n_r;
    vg.n_theta = P.volume_n_theta;
    vg.n_phi = P.volume_n_phi;
    vg.theta_step = PI / float(P.volume_n_theta);
    vg.phi_step = TWO_PI / float(P.volume_n_phi);
    vg.law = make_law(P.volume_spacing, P.volume_r_inner, P.volume_r_outer, P.volume_exponent,
                      P.volume_n_r);

    float3 seed = float3(seeds[line]);
    device int* run = runs + gid * uint(P.max_deposits);

    // The seed voxel comes first. Each half starts from it, so the run holds it once.
    int seed_voxel = voxel_index(vg, seed);
    run[0] = seed_voxel;
    PaintEnd back = paint_half(nodes, g, c, vg, P.paint_step, P.max_deposits, run, 1, false,
                               seed_voxel, seed, -1.0f);
    PaintEnd fwd = paint_half(nodes, g, c, vg, P.paint_step, P.max_deposits, run, back.deposits,
                              back.overflow, seed_voxel, seed, 1.0f);

    bool painted = false;
    if (back.code <= END_OUTER && fwd.code <= END_OUTER) {
        int map_size = P.map_n_theta * P.map_n_phi;
        float log_back = map_value(back.code == END_INNER ? maps : maps + map_size,
                                   P.map_n_theta, P.map_n_phi, back.foot);
        float log_fwd = map_value(fwd.code == END_INNER ? maps : maps + map_size,
                                  P.map_n_theta, P.map_n_phi, fwd.foot);
        // The mean of the two feet in linear Q-perp. A foot on a NaN part of a map gives no
        // value.
        float value = NAN;
        if (isfinite(log_back) && isfinite(log_fwd)) {
            value = 0.5f * (pow(10.0f, log_back) + pow(10.0f, log_fwd));
        }

        // B.r at each inner foot; zero where the foot is on the outer sphere.
        float3 zero = float3(0.0f);
        float radial_back = 0.0f;
        float radial_fwd = 0.0f;
        if (back.code == END_INNER) {
            radial_back = dot(evaluate(nodes, g, back.foot, zero, zero, 1.0f, false).b, back.foot);
        }
        if (fwd.code == END_INNER) {
            radial_fwd = dot(evaluate(nodes, g, fwd.foot, zero, zero, 1.0f, false).b, fwd.foot);
        }
        float polarity;
        if (P.closed_dominant != 0) {
            // The foot with the larger |B.r| gives the sign. The backward foot wins a tie.
            polarity = sign(abs(radial_fwd) > abs(radial_back) ? radial_fwd : radial_back);
        } else {
            // The two opposite feet of a closed line cancel.
            polarity = sign(sign(radial_back) + sign(radial_fwd));
        }

        if (isfinite(value) && value > 0.0f) {
            painted = true;
            float signed_value = polarity * value;
            for (int k = 0; k < fwd.deposits; k++) {
                int voxel = run[k];
                add_float(&sum_q[voxel], value);
                atomic_fetch_add_explicit(&count[voxel], 1u, memory_order_relaxed);
                if (signed_value != 0.0f) {
                    add_float(&sum_pol[voxel], signed_value);
                }
            }
        }
    }
    device uchar* info = line_info + line * 4;
    info[0] = uchar(back.code);
    info[1] = uchar(fwd.code);
    info[2] = uchar(fwd.overflow ? 1 : 0);
    info[3] = uchar(painted ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------
// Pass 3: voxel means

// Replaces the sum of each voxel with log10 of its mean (NaN where no line painted, and where the
// mean is not positive or not finite), and the polarity sum with its sign.
kernel void voxel_means(constant Params& P [[buffer(0)]],
                        device float* sum_q [[buffer(1)]],
                        const device uint* count [[buffer(2)]],
                        device float* sum_pol [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    uint voxel = P.base + gid;
    uint lines = count[voxel];
    float value = NAN;
    if (lines > 0u) {
        float mean = sum_q[voxel] / float(lines);
        if (isfinite(mean) && mean > 0.0f) {
            value = log10(mean);
        }
    }
    sum_q[voxel] = value;
    sum_pol[voxel] = sign(sum_pol[voxel]);
}
