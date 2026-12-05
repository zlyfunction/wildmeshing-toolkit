#include "VolumeMap.hpp"

#include "volume_atlas.hpp"
#include "volume_complex.hpp"
#include "volume_geometry.hpp"

#include <wmtk/history/Replay.hpp>
#include <wmtk/utils/Logger.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <iterator>
#include <list>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace wmtk::components::tracking {

using namespace volume;

namespace {

/// Why an operation's map could not be built.
struct Fail : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

constexpr uint64_t kNone = history::kNoVertex;

/// A point on a face: the face (sorted corners) and barycentric coordinates in that order.
using FacePoint = std::pair<Tri, Eigen::Vector3d>;
/// A map of face points, one way or the other (`forward`).
/// A point on a face exactly: the face and barycentric coordinates in that order.
using QW = std::array<wmtk::Rational, 3>;
using QFacePoint = std::pair<Tri, QW>;
/// The same in double-doubles, each coordinate within its bound of the exact one.
using DW = std::array<dd::Bounded, 3>;
using DFacePoint = std::pair<Tri, DW>;
/// A map of face points, in doubles and, where it has one (`q`), exactly: the cap map a pair
/// takes points across its non-fixed faces by.
struct CapFn
{
    std::function<FacePoint(const Tri&, const Eigen::Vector3d&, bool forward)> d;
    std::function<QFacePoint(const Tri&, const QW&, bool forward)> q;
    /// q() in double-doubles, where the bounds decide which piece the point is in and which
    /// face its image is on; nothing otherwise (then q() maps it).
    std::function<std::optional<DFacePoint>(const Tri&, const DW&, bool forward)> dd;
    /// The pieces of a face (convex polygons in its coordinates, covering it) on which `q` is
    /// affine; none: the whole face.
    std::function<std::vector<std::vector<QW>>(const Tri&, bool forward)> cells;
    CapFn() = default;
    template <
        typename F,
        typename = std::enable_if_t<!std::is_same_v<std::decay_t<F>, CapFn>>>
    CapFn(F f)
        : d(std::move(f))
    {}
    FacePoint operator()(const Tri& f, const Eigen::Vector3d& w, const bool forward) const
    {
        return d(f, w, forward);
    }
};
/// A translation of face points between two namings of the same faces.
struct Rename
{
    std::function<FacePoint(const Tri&, const Eigen::Vector3d&)> d;
    std::function<QFacePoint(const Tri&, const QW&)> q;
    /// q() in double-doubles, where bounds decide any branch; nothing otherwise.
    std::function<std::optional<DFacePoint>(const Tri&, const DW&)> dd;
    /// Where the renaming of a face is piecewise (a split face's coordinates going to the piece
    /// of the corner nearest the opposite): the positions in the face of the corners it chooses
    /// among, in the order it breaks ties by; empty where it is affine.
    std::function<std::vector<int>(const Tri&)> chooses;
    Rename() = default;
    Rename(std::nullptr_t) {}
    explicit operator bool() const { return bool(d); }
    FacePoint operator()(const Tri& f, const Eigen::Vector3d& w) const { return d(f, w); }
};

int index_in(const Tri& t, const Vid v)
{
    return int(std::find(t.begin(), t.end(), v) - t.begin());
}

int index_in(const Tet& t, const Vid v)
{
    return int(std::find(t.begin(), t.end(), v) - t.begin());
}

Faces minus(const Faces& a, const Faces& b)
{
    Faces out;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::inserter(out, out.end()));
    return out;
}

Faces intersect(const Faces& a, const Faces& b)
{
    Faces out;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::inserter(out, out.end()));
    return out;
}

Tets with_vertex(const Tets& T, const Vid v)
{
    Tets out;
    for (const Tet& t : T) {
        if (contains(t, v)) out.push_back(t);
    }
    return out;
}

Tets merged(const Tets& a, const Tets& b)
{
    Tets out = a;
    std::set<Tet> k = keys(a);
    for (const Tet& t : b) {
        if (k.insert(sorted(t)).second) out.push_back(t);
    }
    return out;
}

using history::ExactPoint;
using Rat = wmtk::Rational;

/// Barycentric coordinates exactly (summing to one).
using QBary = std::array<Rat, 4>;
inline bool dbg_off(const char* k) { const char* v = std::getenv("WMTK_DBG_OFF"); return v && std::strstr(v, k); } // DBG
/// Barycentric coordinates in double-doubles, each within its bound of the exact one.
using DBary = std::array<dd::Bounded, 4>;

/// x rounded to `terms` doubles (a nonoverlapping expansion: the rounding, then the rounding of
/// what is left, ...), as a rational: bounded in size, so a point carried through many
/// operations at that precision does not grow.
Rat round_terms(const Rat& x, const size_t terms)
{
    Rat sum(0.), r = x;
    for (size_t k = 0; k < terms; ++k) {
        if (r.get_sign() == 0) break;
        const Rat t(r.to_double());
        sum = sum + t;
        r = r - t;
    }
    return sum;
}

ExactPoint round_terms(const ExactPoint& x, const size_t terms)
{
    return {{round_terms(x[0], terms), round_terms(x[1], terms), round_terms(x[2], terms)}};
}

/// b with each coordinate rounded to `terms` doubles, scaled exactly to sum to one.
/// b (made non-negative and to sum to one) with every coordinate but the largest rounded to
/// `terms` doubles and the largest one minus the others: the four sum to one exactly and are
/// dyadic -- no odd denominators to grow through the operations. The largest is at least 1/4,
/// the others at most 3/4 together, so it stays above 1/8; each moves by at most 3 2^-53terms.
void round_bary(QBary& b, const size_t terms)
{
    Rat sum(0.);
    for (auto& c : b) {
        if (c.get_sign() < 0) c = Rat(0.);
        sum = sum + c;
    }
    if (!(sum == Rat(1.))) {
        for (auto& c : b) c = c / sum;
    }
    int m = 0;
    for (int c = 1; c < 4; ++c) {
        if (b[c] > b[m]) m = c;
    }
    Rat rest(0.);
    for (int c = 0; c < 4; ++c) {
        if (c == m) continue;
        b[c] = round_terms(b[c], terms);
        if (b[c].get_sign() < 0) b[c] = Rat(0.);
        rest = rest + b[c];
    }
    b[m] = Rat(1.) - rest;
}

Eigen::Vector4d bary_d(const QBary& b)
{
    return Eigen::Vector4d(b[0].to_double(), b[1].to_double(), b[2].to_double(), b[3].to_double());
}

QBary bary_q(const Eigen::Vector4d& b)
{
    QBary q = {{Rat(std::max(b[0], 0.)), Rat(std::max(b[1], 0.)), Rat(std::max(b[2], 0.)), Rat(std::max(b[3], 0.))}};
    Rat sum = q[0] + q[1] + q[2] + q[3];
    for (auto& c : q) c = c / sum;
    return q;
}

Rat exact_det(const ExactPoint& a, const ExactPoint& b, const ExactPoint& c, const ExactPoint& d)
{
    const Rat x1 = b[0] - a[0], y1 = b[1] - a[1], z1 = b[2] - a[2];
    const Rat x2 = c[0] - a[0], y2 = c[1] - a[1], z2 = c[2] - a[2];
    const Rat x3 = d[0] - a[0], y3 = d[1] - a[1], z3 = d[2] - a[2];
    return x1 * (y2 * z3 - y3 * z2) - y1 * (x2 * z3 - x3 * z2) + z1 * (x2 * y3 - x3 * y2);
}

/**
 * An edit's positions before and after it: rounded, and exactly where the history holds exact
 * ones (an application's vertices not rounded yet, whose tets may be flat or turned over at the
 * roundings). Where it does, a point is located in the tets exactly -- the point as the
 * rational of its doubles -- and placed by its coordinates at the exact positions, rounded once.
 */
struct EditGeometry
{
    const history::VolumeEdit* e_src = nullptr;
    Positions X[2];
    /// Pointers into e_src->exact / e_src->moved_exact for vertices with exact positions (null
    /// for vertices at their doubles). Valid for the lifetime of e_src.
    std::vector<const ExactPoint*> exact_ptr[2];
    /// The positions exactly. Built on demand by ensure_q() when lazy.
    mutable std::vector<ExactPoint> Xq[2];
    bool exact = false;
    mutable bool q_ready = true;
    /// Locations locate() decided only exactly (neither doubles nor double-doubles could).
    mutable size_t n_exact_locates = 0;

    explicit EditGeometry(const history::VolumeEdit& e, const bool lazy = false)
        : e_src(&e)
        , exact(e.has_exact())
    {
        X[0] = e.positions;
        X[1] = e.positions_after();
        const size_t nv = X[0].size();
        for (int s = 0; s < 2; ++s) {
            at_double[s].assign(nv, 1);
            off_double[s].assign(nv, 0.);
            exact_ptr[s].assign(nv, nullptr);
        }
        if (exact) {
            for (const auto& [v, q] : e.exact) {
                exact_ptr[0][v] = &q;
                exact_ptr[1][v] = &q;
            }
            for (const auto& [v, _] : e.moved) exact_ptr[1][v] = nullptr;
            for (const auto& [v, q] : e.moved_exact) exact_ptr[1][v] = &q;
            for (int s = 0; s < 2; ++s) {
                for (size_t v = 0; v < nv; ++v) {
                    const ExactPoint* qp = exact_ptr[s][v];
                    if (!qp) continue;
                    at_double[s][v] = X[s][v].allFinite() && *qp == to_q(X[s][v]);
                    if (!at_double[s][v]) {
                        double d = 0;
                        for (int c = 0; c < 3; ++c) {
                            const Rat diff = (*qp)[c] - Rat(X[s][v][c]);
                            const double ed = std::abs(diff.to_double());
                            d = std::max(d, ed + std::ldexp(ed, -50) + 1e-300); // rounded up
                        }
                        off_double[s][v] =
                            X[s][v].allFinite() ? d : std::numeric_limits<double>::infinity();
                    }
                }
            }
        }
        if (lazy) {
            q_ready = false;
        } else if (exact) {
            Xq[0] = e.exact_positions();
            Xq[1] = e.exact_positions_after();
        } else {
            Xq[0] = to_q(X[0]);
            Xq[1] = to_q(X[1]);
        }
    }
    void ensure_q() const
    {
        if (q_ready) return;
        if (exact) {
            Xq[0] = e_src->exact_positions();
            Xq[1] = e_src->exact_positions_after();
        } else {
            Xq[0] = to_q(X[0]);
            Xq[1] = to_q(X[1]);
        }
        q_ready = true;
    }
    /// Whether a vertex's exact position is its double, and how far it is from it at most (0
    /// at its double), in each coordinate.
    std::vector<char> at_double[2];
    std::vector<double> off_double[2];

    /// p's coordinates in a tet whose corners are at their doubles, in doubles, where they are
    /// provably within 2^-51 of the exact ones for the point p is the rounding of (by at most
    /// `delta` in each coordinate): `in` 1 if provably in the closed tet (and `b` then those
    /// coordinates), -1 if provably out of it, 0 if the doubles cannot tell or are not that
    /// close (then exact arithmetic decides).
    static int filtered(
        const Positions& P,
        const Tet& t,
        const Eigen::Vector3d& p,
        const double delta,
        Eigen::Vector4d& b)
    {
        return filtered_barycentric(P, t, p, delta, b);
    }
    /// The tet of T (side 0: before, 1: after) holding p, as locate_in() gives it; `pq`, if
    /// given, is p exactly (a point an operation before placed exactly, p its rounding).
    template <typename Accept>
    std::optional<Location> locate(
        const int side,
        const Tets& T,
        const Eigen::Vector3d& p,
        const Accept& accept,
        const ExactPoint* given = nullptr) const
    {
        return locate(
            side,
            T,
            p,
            accept,
            given != nullptr,
            [given]() { return given; },
            [&]() { return given ? dd::of(*given) : dd::of(p); });
    }
    /// The same, `pq` made by get() only where neither doubles nor double-doubles (of
    /// get_dd(), pq within its bounds) can tell; has_given: there is one.
    template <typename Accept, typename Get, typename GetDD>
    std::optional<Location> locate(
        const int side,
        const Tets& T,
        const Eigen::Vector3d& p,
        const Accept& accept,
        const bool has_given,
        const Get& get,
        const GetDD& get_dd) const
    {
        std::optional<dd::Point> pd_made;
        if (!p.allFinite()) return std::nullopt;
        const Positions& P = X[side];
        // p exactly, and the positions exactly, made only where the doubles cannot tell
        std::optional<ExactPoint> pq_made;
        const auto exact_p = [&]() -> const ExactPoint& {
            if (has_given) return *get();
            if (!pq_made) pq_made = ExactPoint{{Rat(p[0]), Rat(p[1]), Rat(p[2])}};
            return *pq_made;
        };
        for (size_t k = 0; k < T.size(); ++k) {
            if (!accept(k)) continue;
            const Tet& t = T[k];
            Eigen::Vector3d lo = P[t[0]], hi = lo;
            for (int c = 1; c < 4; ++c) {
                lo = lo.cwiseMin(P[t[c]]);
                hi = hi.cwiseMax(P[t[c]]);
            }
            // the box of the roundings, grown past them: a candidate filter only
            const double m = 1e-12 * ((hi - lo).maxCoeff() + hi.cwiseAbs().maxCoeff() +
                                      lo.cwiseAbs().maxCoeff());
            if (((p.array() < lo.array() - m) || (p.array() > hi.array() + m)).any()) continue;
            if (at_double[side][t[0]] && at_double[side][t[1]] && at_double[side][t[2]] &&
                at_double[side][t[3]]) {
                // doubles first, where they can tell; p is pq's rounding (or pq itself)
                const double delta =
                    has_given ? std::ldexp(p.cwiseAbs().maxCoeff(), -52) + 1e-300 : 0.;
                Eigen::Vector4d fb;
                const int in = filtered(P, t, p, delta, fb);
                if (in < 0) continue;
                if (in > 0) {
                    if (!accept(k)) continue;
                    return Location{k, fb, fb.minCoeff()};
                }
            }
            if (!dbg_off("k0loc")) { // DBG
                // double-doubles next, on the exact corners: strictly in or provably out
                if (!pd_made) pd_made = get_dd();
                const std::array<dd::Point, 4> c = {
                    {dd_at(side, t[0]), dd_at(side, t[1]), dd_at(side, t[2]), dd_at(side, t[3])}};
                DBary l;
                const int w = volume::dd_where(*pd_made, c, &l);
                if (w < 0) continue;
                if (w > 0) {
                    Location L{k, Eigen::Vector4d::Zero(), 0};
                    for (int i = 0; i < 4; ++i) L.b[i] = l[i].v.hi;
                    L.min_coordinate = L.b.minCoeff();
                    return L;
                }
            }
            ++n_exact_locates;
            ensure_q();
            const std::vector<ExactPoint>& Q = Xq[side];
            const ExactPoint& pq = exact_p();
            const Rat v = exact_det(Q[t[0]], Q[t[1]], Q[t[2]], Q[t[3]]);
            if (v.get_sign() == 0) continue;
            Location L{k, Eigen::Vector4d::Zero(), 0};
            bool in = true;
            for (int c = 0; c < 4 && in; ++c) {
                std::array<ExactPoint, 4> w = {{Q[t[0]], Q[t[1]], Q[t[2]], Q[t[3]]}};
                w[c] = pq;
                const Rat l = exact_det(w[0], w[1], w[2], w[3]) / v;
                in = l.get_sign() >= 0;
                L.b[c] = l.to_double();
            }
            if (!in) continue;
            L.min_coordinate = L.b.minCoeff();
            return L;
        }
        // In none exactly. A point an operation before placed exactly is then out of these
        // tets. One given as doubles (a caller's, which may be another call's rounding just
        // off the tets' faces): where the doubles find it. On an exact-position edit, whose
        // tets at the doubles may be slivers: the tet at the doubles holding it exactly, as
        // locate_q() takes it; else the tet it is just out of only where its coordinates made
        // non-negative move it by no more than its own rounding (half a unit in the last
        // place of each of its doubles) and that of placing it -- next to a sliver, a point a
        // rounding away from a face can have a coordinate of -0.8, and making that zero moved it
        // across the sliver; such a point is out of the operation.
        if (has_given) return std::nullopt;
        if (!exact) return locate_in(T, X[side], p, accept);
        if (const auto l = locate_at_doubles(side, T, exact_p(), accept)) {
            Eigen::Vector4d b;
            for (int c = 0; c < 4; ++c) b[c] = l->second[c].to_double();
            return Location{l->first, b, b.minCoeff()};
        }
        const auto l = locate_in(T, X[side], p, accept);
        if (!l) return l;
        const Tet& t = T[l->tet];
        Eigen::Vector3d y = Eigen::Vector3d::Zero();
        double M = p.cwiseAbs().maxCoeff();
        for (int c = 0; c < 4; ++c) {
            y += l->b[c] * X[side][t[c]];
            M = std::max(M, X[side][t[c]].cwiseAbs().maxCoeff());
        }
        // |p - y| exact to within the rounding of y (four products and sums, each coordinate)
        // and of the norm; p stands for any point within half an ulp of each coordinate
        const double bound = std::sqrt(3.) * (std::ldexp(p.cwiseAbs().maxCoeff(), -53) + 8 * dd::kU * M);
        if (!((y - p).norm() <= dd::up(bound))) return std::nullopt;
        return l;
    }
    /// The tet of T (side) holding pq exactly, and pq's exact coordinates there; nothing if none.
    /// With `slack` > 0, if no accepted tet holds pq exactly but one of another region does (pq
    /// across a face between regions): the accepted tet pq is out of by at most slack (its
    /// distance to each face plane it is out of), the least out, pq's coordinates there made
    /// non-negative -- pq moved by at most slack, a bound on how far the point it stands for is
    /// (the rounding of its representation), never a fixed tolerance.
    template <typename Accept>
    std::optional<std::pair<size_t, QBary>> locate_q(
        const int side,
        const Tets& T,
        const ExactPoint& pq,
        const Accept& accept,
        const double slack = 0) const
    {
        ensure_q();
        if (auto l = locate_q_strict(side, T, pq, accept)) return l;
        if (!(slack > 0)) return std::nullopt;
        // Only across a face between regions: pq in a tet of the operation of another region.
        // Out of all its tets, the point is out of the operation, in a tet next to it.
        if (!locate_q_strict(side, T, pq, [&](size_t k) { return !accept(k); })) return std::nullopt;
        const Positions& P = X[side];
        const std::vector<ExactPoint>& Q = Xq[side];
        const Eigen::Vector3d p = to_d(pq);
        std::optional<std::pair<size_t, QBary>> best;
        double best_out = 0;
        for (size_t k = 0; k < T.size(); ++k) {
            if (!accept(k)) continue;
            const Tet& t = T[k];
            Eigen::Vector3d lo = P[t[0]], hi = lo;
            for (int c = 1; c < 4; ++c) {
                lo = lo.cwiseMin(P[t[c]]);
                hi = hi.cwiseMax(P[t[c]]);
            }
            const double m = 2 * slack + 1e-12 * ((hi - lo).maxCoeff() + hi.cwiseAbs().maxCoeff() +
                                                  lo.cwiseAbs().maxCoeff());
            if (((p.array() < lo.array() - m) || (p.array() > hi.array() + m)).any()) continue;
            if (!exact) {
                const double M = std::max(
                    {1.0, p.cwiseAbs().maxCoeff(), lo.cwiseAbs().maxCoeff(), hi.cwiseAbs().maxCoeff()});
                bool d_in = true;
                for (int c = 0; c < 4 && d_in; ++c) {
                    const Eigen::Vector3d &o = P[t[c]], &u = P[t[(c + 1) % 4]],
                                          &v = P[t[(c + 2) % 4]], &w = P[t[(c + 3) % 4]];
                    const Eigen::Vector3d nv = (v - u).cross(w - u);
                    const double vol_d = (o - u).dot(nv);
                    const double nvn = nv.norm();
                    if (std::abs(vol_d) <= 1e-100 || nvn <= 1e-150) continue;
                    const double sgn_v = vol_d > 0.0 ? 1.0 : -1.0;
                    const double bound =
                        (slack + 64.0 * std::numeric_limits<double>::epsilon() * M) * nvn + 1e-280;
                    if (sgn_v * (p - u).dot(nv) < -bound) d_in = false;
                }
                if (!d_in) continue;
            }
            const Rat V = exact_det(Q[t[0]], Q[t[1]], Q[t[2]], Q[t[3]]);
            if (V.get_sign() == 0) continue;
            auto l = q_barycentric(pq, Q[t[0]], Q[t[1]], Q[t[2]], Q[t[3]]);
            if (!l) continue;
            // distance out of face c's plane: -l_c |V| / |n_c|, n_c the opposite face's doubled
            // area vector
            double out = 0;
            bool ok = true;
            for (int c = 0; c < 4 && ok; ++c) {
                if ((*l)[c].get_sign() >= 0) continue;
                const Eigen::Vector3d &u = P[t[(c + 1) % 4]], &v = P[t[(c + 2) % 4]],
                                      &w = P[t[(c + 3) % 4]];
                const double area2 = (v - u).cross(w - u).norm();
                const double dist =
                    (-(*l)[c]).to_double() * std::abs(V.to_double()) / std::max(area2, 1e-300);
                ok = dist <= slack;
                out = std::max(out, dist);
            }
            if (!ok || (best && !(out < best_out))) continue;
            for (auto& c : *l) {
                if (c.get_sign() < 0) c = Rat(0.);
            }
            const Rat sum = (*l)[0] + (*l)[1] + (*l)[2] + (*l)[3];
            for (auto& c : *l) c = c / sum;
            best = std::make_pair(k, std::move(*l));
            best_out = out;
        }
        return best;
    }
    /// The tet of T (side) holding pq exactly at the doubles of the positions, and pq's exact
    /// coordinates there; nothing if none.
    template <typename Accept>
    std::optional<std::pair<size_t, QBary>> locate_at_doubles(
        const int side,
        const Tets& T,
        const ExactPoint& pq,
        const Accept& accept) const
    {
        const Positions& P = X[side];
        const Eigen::Vector3d p = to_d(pq);
        for (size_t k = 0; k < T.size(); ++k) {
            if (!accept(k)) continue;
            const Tet& t = T[k];
            Eigen::Vector3d lo = P[t[0]], hi = lo;
            for (int c = 1; c < 4; ++c) {
                lo = lo.cwiseMin(P[t[c]]);
                hi = hi.cwiseMax(P[t[c]]);
            }
            if (((p.array() < lo.array()) || (p.array() > hi.array())).any()) continue;
            const auto l = q_barycentric(pq, to_q(P[t[0]]), to_q(P[t[1]]), to_q(P[t[2]]), to_q(P[t[3]]));
            if (!l) continue;
            bool in = true;
            for (const Rat& c : *l) in = in && c.get_sign() >= 0;
            if (in) return std::make_pair(k, *l);
        }
        return std::nullopt;
    }
    template <typename Accept>
    std::optional<std::pair<size_t, QBary>>
    locate_q_strict(const int side, const Tets& T, const ExactPoint& pq, const Accept& accept) const
    {
        ensure_q();
        const Positions& P = X[side];
        const std::vector<ExactPoint>& Q = Xq[side];
        const Eigen::Vector3d p = to_d(pq);
        // how far p is from pq, per coordinate (the rounding to nearest, rounded up)
        const double ep = std::ldexp(p.cwiseAbs().maxCoeff(), -52) + 1e-300;
        for (size_t k = 0; k < T.size(); ++k) {
            if (!accept(k)) continue;
            const Tet& t = T[k];
            Eigen::Vector3d lo = P[t[0]], hi = lo;
            double ev = 0; // how far a corner's double is from its exact position, at most
            bool doubles = true;
            for (int c = 0; c < 4; ++c) {
                lo = lo.cwiseMin(P[t[c]]);
                hi = hi.cwiseMax(P[t[c]]);
                ev = std::max(ev, off_double[side][t[c]]);
                doubles = doubles && at_double[side][t[c]];
            }
            // the exact tet's box is within ev of the doubles', pq within ep of p: a tet whose
            // box so grown does not hold p cannot hold pq
            const double m = ep + ev;
            if (((p.array() < lo.array() - m) || (p.array() > hi.array() + m)).any()) continue;
            if (doubles) {
                // corners at their doubles: the doubles' bound tells most tets out
                Eigen::Vector4d fb;
                if (filtered(P, t, p, ep, fb) < 0) continue;
            }
            const auto l = q_barycentric(pq, Q[t[0]], Q[t[1]], Q[t[2]], Q[t[3]]);
            if (!l) continue;
            bool in = true;
            for (const Rat& c : *l) in = in && c.get_sign() >= 0;
            if (in) return std::make_pair(k, *l);
        }
        return std::nullopt;
    }
    /// A vertex's exact position as double-doubles (its double where it is at it), once.
    const dd::Point& dd_at(const int side, const Vid v) const
    {
        auto& cache = dd_pos[side];
        if (cache.size() != X[side].size()) {
            cache.assign(X[side].size(), dd::Point{});
            dd_done[side].assign(X[side].size(), 0);
        }
        if (!dd_done[side][v]) {
            cache[v] = at_double[side][v] ? dd::of(X[side][v]) : dd::of(*exact_ptr[side][v]);
            dd_done[side][v] = 1;
        }
        return cache[v];
    }
    mutable std::vector<dd::Point> dd_pos[2];
    mutable std::vector<char> dd_done[2];

    /// locate_q() in double-doubles, for p known to within its bounds: 1 and the tet (an
    /// accepted one) holding p provably strictly inside, with p's coordinates there; -1 if p is
    /// provably strictly out of every tet of T; 0 if the bounds cannot tell, or p is inside a
    /// tet `accept` does not take (then locate_q() decides, exactly, with its slack).
    template <typename Accept>
    int locate_dd(
        const int side,
        const Tets& T,
        const dd::Point& p,
        const Accept& accept,
        std::pair<size_t, DBary>& out) const
    {
        const Positions& P = X[side];
        Eigen::Vector3d plo, phi;
        for (int d = 0; d < 3; ++d) {
            plo[d] = p[d].lower();
            phi[d] = p[d].upper();
        }
        for (size_t k = 0; k < T.size(); ++k) {
            const Tet& t = T[k];
            Eigen::Vector3d lo = P[t[0]], hi = lo;
            double ev = 0;
            for (int c = 0; c < 4; ++c) {
                lo = lo.cwiseMin(P[t[c]]);
                hi = hi.cwiseMax(P[t[c]]);
                ev = std::max(ev, off_double[side][t[c]]);
            }
            // the exact tet's box is within ev of the doubles', padded outwards against rounding
            const Eigen::Vector3d pad(
                dd::up(ev + 2 * dd::kU * std::max(std::abs(lo[0]), std::abs(hi[0]))),
                dd::up(ev + 2 * dd::kU * std::max(std::abs(lo[1]), std::abs(hi[1]))),
                dd::up(ev + 2 * dd::kU * std::max(std::abs(lo[2]), std::abs(hi[2]))));
            if (((phi.array() < lo.array() - pad.array()) ||
                 (plo.array() > hi.array() + pad.array()))
                    .any()) {
                continue;
            }
            const std::array<dd::Point, 4> c = {
                {dd_at(side, t[0]), dd_at(side, t[1]), dd_at(side, t[2]), dd_at(side, t[3])}};
            DBary l;
            const int w = volume::dd_where(p, c, &l);
            if (w < 0) continue;
            if (w == 0 || !accept(k)) return 0;
            out = {k, l};
            return 1;
        }
        return -1;
    }
    ExactPoint place_q(const int side, const Tet& t, const QBary& b) const
    {
        ensure_q();
        std::array<const QPoint*, 4> c = {{&Xq[side][t[0]], &Xq[side][t[1]], &Xq[side][t[2]], &Xq[side][t[3]]}};
        return q_combine(b, c);
    }
    /// The point of tet t (side) with coordinates b, exactly (where the positions are exact).
    ExactPoint place_exact(const int side, const Tet& t, const Eigen::Vector4d& b) const
    {
        ensure_q();
        std::array<Rat, 4> w;
        Rat sum(0.);
        for (int c = 0; c < 4; ++c) {
            w[c] = Rat(std::max(b[c], 0.));
            sum = sum + w[c];
        }
        ExactPoint y = {{Rat(0.), Rat(0.), Rat(0.)}};
        for (int c = 0; c < 4; ++c) {
            const Rat wc = w[c] / sum;
            for (int d = 0; d < 3; ++d) y[d] = y[d] + wc * Xq[side][t[c]][d];
        }
        return y;
    }
    /// The point of tet t (side) with coordinates b.
    Eigen::Vector3d place(const int side, const Tet& t, const Eigen::Vector4d& b) const
    {
        if (!exact) {
            Eigen::Vector3d y = Eigen::Vector3d::Zero();
            for (int c = 0; c < 4; ++c) y += b[c] * X[side][t[c]];
            return y;
        }
        ensure_q();
        std::array<Rat, 4> w;
        Rat sum(0.);
        for (int c = 0; c < 4; ++c) {
            w[c] = Rat(b[c]);
            sum = sum + w[c];
        }
        ExactPoint y = {{Rat(0.), Rat(0.), Rat(0.)}};
        for (int c = 0; c < 4; ++c) {
            for (int d = 0; d < 3; ++d) y[d] = y[d] + w[c] * Xq[side][t[c]][d];
        }
        return Eigen::Vector3d(
            (y[0] / sum).to_double(),
            (y[1] / sum).to_double(),
            (y[2] / sum).to_double());
    }
    /// Whether v is at the same place before and after.
    bool stays(const Vid v) const
    {
        if (!exact || (at_double[0][v] && at_double[1][v])) return X[0][v] == X[1][v];
        if (at_double[0][v] != at_double[1][v]) return false;
        if (exact_ptr[0][v] == exact_ptr[1][v]) return true;
        return *exact_ptr[0][v] == *exact_ptr[1][v];
    }
    /// Whether a tet of T (side) is flat, or turned the other way round from the others.
    bool overlap(const int side, const Tets& T) const
    {
        size_t pos = 0, neg = 0, flat = 0;
        for (const Tet& t : T) {
            const int o = exact ? exact_det(Xq[side][t[0]], Xq[side][t[1]], Xq[side][t[2]], Xq[side][t[3]]).get_sign()
                                : orient(X[side][t[0]], X[side][t[1]], X[side][t[2]], X[side][t[3]]);
            (o > 0 ? pos : o < 0 ? neg : flat)++;
        }
        return flat > 0 || (pos > 0 && neg > 0);
    }
};

// ------------------------------------------------------------------ surfaces: exact clipping
// Surfaces go through an operation as convex planar polygons cut, exactly, into the pieces on
// which each local map is affine, their vertices mapped by the exact point map.

/// A hash of an exact point, from its rationals' limbs.
struct QPointHash
{
    size_t operator()(const QPoint& x) const
    {
        size_t h = 1469598103934665603ull;
        const auto mix = [&h](const mpz_srcptr z) {
            h = (h ^ size_t(mpz_sgn(z) + 1)) * 1099511628211ull;
            for (size_t i = 0; i < mpz_size(z); ++i) h = (h ^ size_t(mpz_getlimbn(z, i))) * 1099511628211ull;
        };
        for (const auto& c : x) {
            mix(mpq_numref(c.value));
            mix(mpq_denref(c.value));
        }
        return h;
    }
};
struct QPointEq
{
    bool operator()(const QPoint& a, const QPoint& b) const
    {
        return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    }
};

/// A vertex of a polygon piece: its id, its exact coordinates in the piece's tet (in the tet's
/// vertex order), and its exact position in the space being cut.
struct PieceVertex
{
    uint32_t id = 0;
    QBary b;
    QPoint x;
};
/// A convex planar polygon in one tet, of an operation's or a pair's naming; `poly` names the
/// polygon it is a piece of.
struct Piece
{
    Tet t;
    std::vector<PieceVertex> v;
    uint32_t poly = 0;
};

/// What the pairs share while they cut and map an operation's pieces: fresh vertex ids, and per
/// space (a pair's side, the operation's before and after) the id of each exact point, so a
/// point reached twice -- on an edge two pieces share -- is one vertex.
struct PieceContext
{
    uint32_t next_id = 0;
    std::map<std::pair<const void*, int>, std::unordered_map<QPoint, uint32_t, QPointHash, QPointEq>> ids;
    struct BarySupportEq
    {
        bool operator()(
            const std::vector<std::pair<Vid, Rat>>& a,
            const std::vector<std::pair<Vid, Rat>>& b) const
        {
            return a == b;
        }
    };
    struct BarySupportHash
    {
        size_t operator()(const std::vector<std::pair<Vid, Rat>>& s) const
        {
            size_t h = 1469598103934665603ull;
            const auto mix = [&h](const mpz_srcptr z) {
                h = (h ^ size_t(mpz_sgn(z) + 1)) * 1099511628211ull;
                for (size_t i = 0; i < mpz_size(z); ++i)
                    h = (h ^ size_t(mpz_getlimbn(z, i))) * 1099511628211ull;
            };
            for (const auto& [v, r] : s) {
                h = (h ^ size_t(v + 1)) * 1099511628211ull;
                mix(mpq_numref(r.value));
                mix(mpq_denref(r.value));
            }
            return h;
        }
    };
    std::map<
        std::pair<const void*, int>,
        std::unordered_map<std::vector<std::pair<Vid, Rat>>, uint32_t, BarySupportHash, BarySupportEq>>
        bary_ids;
    uint32_t id_of(const void* space, const int side, const QPoint& x)
    {
        auto& m = ids[{space, side}];
        const auto it = m.find(x);
        if (it != m.end()) return it->second;
        const uint32_t id = next_id++;
        m.emplace(x, id);
        return id;
    }
    uint32_t id_of_bary(const void* space, const int side, const Tet& t, const QBary& b)
    {
        std::vector<std::pair<Vid, Rat>> sup;
        sup.reserve(4);
        for (int c = 0; c < 4; ++c) {
            if (b[c].get_sign() != 0) sup.emplace_back(t[c], b[c]);
        }
        std::sort(sup.begin(), sup.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        auto& m = bary_ids[{space, side}];
        const auto it = m.find(sup);
        if (it != m.end()) return it->second;
        const uint32_t id = next_id++;
        m.emplace(std::move(sup), id);
        return id;
    }
    void seed(const void* space, const int side, const QPoint& x, const uint32_t id)
    {
        ids[{space, side}].emplace(x, id);
    }
};

/// Fast error-bounded double filter for sign of qdet(a, b, c, d), accounting for 0.5-ulp rounding
/// of to_d() on each input point; falls back to zero-allocation exact mpz determinant sign when
/// within the rounding bound.
int exact_det_sign(const QPoint& a, const QPoint& b, const QPoint& c, const QPoint& d)
{
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const Eigen::Vector3d ad = to_d(a), bd = to_d(b), cd = to_d(c), dd = to_d(d);
    const Eigen::Vector3d e1 = bd - ad, e2 = cd - ad, e3 = dd - ad;
    const double det = e1.dot(e2.cross(e3));
    const double e1n = e1.norm(), e2n = e2.norm(), e3n = e3.norm();
    const double M = std::max(
        {ad.cwiseAbs().maxCoeff(),
         bd.cwiseAbs().maxCoeff(),
         cd.cwiseAbs().maxCoeff(),
         dd.cwiseAbs().maxCoeff()});
    const double err =
        24 * eps * (e1n * e2n * e3n + M * (e1n * e2n + e2n * e3n + e3n * e1n)) + 1e-290;
    if (det > err) return 1;
    if (det < -err) return -1;

    struct DetMpzScratch
    {
        mpz_t u[3], v[3], w[3], c0, c1, c2, tot, tmp;
        DetMpzScratch()
        {
            for (int k = 0; k < 3; ++k) {
                mpz_init(u[k]);
                mpz_init(v[k]);
                mpz_init(w[k]);
            }
            mpz_init(c0);
            mpz_init(c1);
            mpz_init(c2);
            mpz_init(tot);
            mpz_init(tmp);
        }
        ~DetMpzScratch()
        {
            for (int k = 0; k < 3; ++k) {
                mpz_clear(u[k]);
                mpz_clear(v[k]);
                mpz_clear(w[k]);
            }
            mpz_clear(c0);
            mpz_clear(c1);
            mpz_clear(c2);
            mpz_clear(tot);
            mpz_clear(tmp);
        }
    };
    thread_local DetMpzScratch sc;

    const auto fill_row = [&](mpz_t row[3], const QPoint& p) {
        const bool same_den =
            mpz_cmp(mpq_denref(p[0].value), mpq_denref(p[1].value)) == 0 &&
            mpz_cmp(mpq_denref(p[0].value), mpq_denref(p[2].value)) == 0;
        for (int k = 0; k < 3; ++k) {
            mpz_mul(row[k], mpq_numref(p[k].value), mpq_denref(a[k].value));
            mpz_submul(row[k], mpq_numref(a[k].value), mpq_denref(p[k].value));
            if (!same_den && mpz_sgn(row[k]) != 0) {
                mpz_mul(sc.tmp, mpq_denref(p[(k + 1) % 3].value), mpq_denref(p[(k + 2) % 3].value));
                mpz_mul(row[k], row[k], sc.tmp);
            }
        }
    };
    fill_row(sc.u, b);
    fill_row(sc.v, c);
    fill_row(sc.w, d);

    mpz_mul(sc.c0, sc.v[1], sc.w[2]);
    mpz_submul(sc.c0, sc.v[2], sc.w[1]);
    mpz_mul(sc.c1, sc.v[2], sc.w[0]);
    mpz_submul(sc.c1, sc.v[0], sc.w[2]);
    mpz_mul(sc.c2, sc.v[0], sc.w[1]);
    mpz_submul(sc.c2, sc.v[1], sc.w[0]);

    mpz_mul(sc.tot, sc.u[0], sc.c0);
    mpz_addmul(sc.tot, sc.u[1], sc.c1);
    mpz_addmul(sc.tot, sc.u[2], sc.c2);
    return mpz_sgn(sc.tot);
}

/// The generic direction ties are broken by: a polygon lying in a cutting plane is taken to the
/// side it would be on moved by an infinitesimal step along it -- one step for every plane, so
/// the choices agree (a piece goes to exactly one of two cells sharing the plane).
const QPoint& tie_direction(const int which)
{
    static const QPoint d0 = {{Rat(1.), Rat(0.5078125), Rat(0.2504882812500)}};
    static const QPoint d1 = {{Rat(0.3330078125), Rat(1.), Rat(0.7001953125)}};
    return which == 0 ? d0 : d1;
}

/// The part of polygon p where val >= 0 (val: a function affine on p, its values at p's
/// vertices): Sutherland-Hodgman on exact signs, a vertex on the line kept. All of p on the
/// line: all of it if tie > 0, none else. A vertex on a crossing edge is interpolated (b and x)
/// and named by `name`. Empty if nothing of positive area is left.
std::vector<PieceVertex> clip_half(
    const std::vector<PieceVertex>& p,
    const std::vector<Rat>& val,
    const int tie,
    const std::function<uint32_t(const PieceVertex&)>& name)
{
    const size_t n = p.size();
    bool pos = false, neg = false;
    for (const Rat& v : val) {
        pos = pos || v.get_sign() > 0;
        neg = neg || v.get_sign() < 0;
    }
    if (!pos && !neg) return tie > 0 ? p : std::vector<PieceVertex>{};
    if (!neg) return p;
    if (!pos) return {};
    std::vector<PieceVertex> out;
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1) % n;
        const int si = val[i].get_sign(), sj = val[j].get_sign();
        if (si >= 0) out.push_back(p[i]);
        if ((si > 0 && sj < 0) || (si < 0 && sj > 0)) {
            const Rat tau = val[i] / (val[i] - val[j]);
            PieceVertex v;
            for (int c = 0; c < 4; ++c) v.b[c] = p[i].b[c] + tau * (p[j].b[c] - p[i].b[c]);
            for (int c = 0; c < 3; ++c) v.x[c] = p[i].x[c] + tau * (p[j].x[c] - p[i].x[c]);
            v.id = name(v);
            out.push_back(std::move(v));
        }
    }
    if (out.size() < 3) return {};
    return out;
}

/// clip_half() by the half-space of points x with sgn * det(a, b, c, x) >= 0, ties broken by
/// tie_direction(). Uses a double orient3d filter first to skip non-crossing polygons without GMP.
std::vector<PieceVertex> clip_plane(
    const std::vector<PieceVertex>& p,
    const QPoint& a,
    const QPoint& b,
    const QPoint& c,
    const int sgn,
    const std::function<uint32_t(const PieceVertex&)>& name)
{
    if (p.empty()) return p;
    // each vertex's side by doubles where their bound tells it, exactly where not; the exact
    // values only there and at the ends of the edges that cross
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const Eigen::Vector3d ad = to_d(a), bd = to_d(b), cd = to_d(c);
    const Eigen::Vector3d e1 = bd - ad, e2 = cd - ad, nrm = e1.cross(e2);
    const double e1n = e1.norm(), e2n = e2.norm(), e12 = e1n * e2n;
    const double Mabc =
        std::max({ad.cwiseAbs().maxCoeff(), bd.cwiseAbs().maxCoeff(), cd.cwiseAbs().maxCoeff()});
    const size_t n = p.size();
    std::vector<int> side(n, 0);
    std::vector<std::optional<Rat>> val(n);
    const auto exact = [&](const size_t i) -> const Rat& {
        if (!val[i]) {
            Rat d = qdet(a, b, c, p[i].x);
            if (sgn < 0) d = -d;
            val[i] = std::move(d);
        }
        return *val[i];
    };
    bool pos = false, neg = false;
    for (size_t i = 0; i < n; ++i) {
        const Eigen::Vector3d xd = to_d(p[i].x);
        const Eigen::Vector3d e3 = xd - ad;
        const double e3n = e3.norm();
        const double M = std::max(Mabc, xd.cwiseAbs().maxCoeff());
        const double err = 24 * eps * (e12 * e3n + M * (e12 + e2n * e3n + e3n * e1n)) + 1e-290;
        const double d = sgn * e3.dot(nrm);
        side[i] = d > err ? 1 : (d < -err ? -1 : exact(i).get_sign());
        pos = pos || side[i] > 0;
        neg = neg || side[i] < 0;
    }
    if (!pos && !neg) {
        // all of p in the plane: the tie direction's side
        const QPoint z = {{Rat(0.), Rat(0.), Rat(0.)}};
        for (int w = 0; w < 2; ++w) {
            const int t = (qdet(a, b, c, tie_direction(w)) - qdet(a, b, c, z)).get_sign() * sgn;
            if (t != 0) return t > 0 ? p : std::vector<PieceVertex>{};
        }
        return p;
    }
    if (!neg) return p;
    if (!pos) return {};
    std::vector<PieceVertex> out;
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1) % n;
        if (side[i] >= 0) out.push_back(p[i]);
        if ((side[i] > 0 && side[j] < 0) || (side[i] < 0 && side[j] > 0)) {
            const Rat& vi = exact(i);
            const Rat& vj = exact(j);
            const Rat tau = vi / (vi - vj);
            PieceVertex v;
            for (int c2 = 0; c2 < 4; ++c2) v.b[c2] = p[i].b[c2] + tau * (p[j].b[c2] - p[i].b[c2]);
            for (int c2 = 0; c2 < 3; ++c2) v.x[c2] = p[i].x[c2] + tau * (p[j].x[c2] - p[i].x[c2]);
            v.id = name(v);
            out.push_back(std::move(v));
        }
    }
    if (out.size() < 3) return {};
    return out;
}

/// The part of p in the closed tet (a, b, c, d) (either way round), ties broken as clip_plane.
std::vector<PieceVertex> clip_tet(
    std::vector<PieceVertex> p,
    const std::array<const QPoint*, 4>& q,
    const std::function<uint32_t(const PieceVertex&)>& name)
{
    const int o = exact_det_sign(*q[0], *q[1], *q[2], *q[3]);
    if (o == 0) return {};
    for (int k = 0; k < 4 && !p.empty(); ++k) {
        // the face opposite corner k, oriented so corner k is on its positive side
        std::array<const QPoint*, 4> w = q;
        const QPoint* corner = w[k];
        std::array<const QPoint*, 3> f;
        int m = 0;
        for (int c = 0; c < 4; ++c) {
            if (c != k) f[m++] = w[c];
        }
        const int s = exact_det_sign(*f[0], *f[1], *f[2], *corner);
        p = clip_plane(p, *f[0], *f[1], *f[2], s, name);
    }
    return p;
}

/// The bounding box of a polygon's vertices' roundings.
std::pair<Eigen::Vector3d, Eigen::Vector3d> box_of(const std::vector<PieceVertex>& p)
{
    Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity()), hi = -lo;
    for (const auto& v : p) {
        const Eigen::Vector3d d = to_d(v.x);
        lo = lo.cwiseMin(d);
        hi = hi.cwiseMax(d);
    }
    return {lo, hi};
}

bool boxes_meet(
    const std::pair<Eigen::Vector3d, Eigen::Vector3d>& a,
    const std::pair<Eigen::Vector3d, Eigen::Vector3d>& b)
{
    // padded by a rounding of the coordinates: a filter only
    const double pad =
        std::max({a.first.cwiseAbs().maxCoeff(), a.second.cwiseAbs().maxCoeff(),
                  b.first.cwiseAbs().maxCoeff(), b.second.cwiseAbs().maxCoeff()}) *
        0x1p-40;
    return !((a.second.array() < b.first.array() - pad).any() ||
             (b.second.array() < a.first.array() - pad).any());
}

std::vector<std::array<uint32_t, 3>> triangulate_convex(
    std::vector<uint32_t> v,
    const std::vector<QPoint>& pos);

} // namespace

/// The tracked faces among an operation's tets, before and after it: per face (sorted local
/// corners), its surface face and its corners in the order the surface history stores them.
struct VolumeMap::Faces
{
    struct Tracked
    {
        Tri face;
        uint64_t fid;
        Tri stored;
    };
    /// Sorted by face.
    std::vector<Tracked> before, after;

    static const Tracked* find(const std::vector<Tracked>& fs, const Tri& f)
    {
        const auto it =
            std::lower_bound(fs.begin(), fs.end(), f, [](const Tracked& a, const Tri& b) {
                return a.face < b;
            });
        return it != fs.end() && it->face == f ? &*it : nullptr;
    }
    static const Tracked* by_fid(const std::vector<Tracked>& fs, const uint64_t fid)
    {
        for (const Tracked& t : fs) {
            if (t.fid == fid) return &t;
        }
        return nullptr;
    }
};

/// One operation's map: patch pairs applied in turn, each to the points in its tets.
struct VolumeMap::OpMap
{
    struct Pair
    {
        virtual ~Pair() = default;
        virtual bool has(const Tet& t, bool forward) const = 0;
        /// Maps a point, its tet (any vertex order) and barycentric coordinates in that order.
        virtual void map(Tet& t, Eigen::Vector4d& b, bool forward) const = 0;
        /// The same, exactly: coordinates as rationals, the image's rounded to `terms` doubles
        /// each (a point carried at that precision). By default through map(), in doubles.
        virtual void map_q(Tet& t, QBary& b, const bool forward, const size_t terms) const
        {
            Eigen::Vector4d d = bary_d(b);
            map(t, d, forward);
            b = bary_q(d);
            round_bary(b, terms);
        }
        /// map_q() in double-doubles, for coordinates known to within their bounds (summing
        /// to 1 exactly): false where the bounds cannot decide a step (nothing changed), for
        /// the caller to map the point exactly. By default never.
        virtual bool map_dd(Tet& t, DBary& b, const bool forward) const
        {
            (void)t;
            (void)b;
            (void)forward;
            return false;
        }
        /// For surfaces: pieces in tets this pair has, cut into the pieces on which it is affine
        /// and mapped -- each a convex polygon in a tet of its other side, its vertices mapped by
        /// the exact point map (map_q), so the pieces and the points agree. A vertex keeps its id
        /// as it moves; a vertex a cut makes gets one from `ctx`.
        virtual void map_pieces(std::vector<Piece>& pieces, bool forward, PieceContext& ctx) const
        {
            (void)pieces;
            (void)forward;
            (void)ctx;
            throw Fail("surfaces: no polygon map for a pair of kind " + kind);
        }
        /// About the memory it holds, in bytes.
        virtual size_t bytes() const = 0;
        std::string kind;
        bool real = true;
    };
    std::vector<std::unique_ptr<Pair>> pairs;
    /// A real vertex after the operation -> its name in the pairs' complex after (a collapse
    /// mapped the other way round).
    std::map<Vid, Vid> rename;
    /// Whether it keeps the tracked surface, so each region (VolumeMapStats::surface_not_kept).
    bool keeps_surface = true;
    /// About the memory it holds, in bytes, and what it shares among its pairs (the cell
    /// index of the cap maps).
    size_t bytes() const
    {
        size_t n = sizeof(*this) + shared_bytes + rename.size() * 48;
        for (const auto& p : pairs) n += p->bytes();
        return n;
    }
    size_t shared_bytes = 0;

    /// Whether a pair mapped the point; `used` collects the pairs that did.
    bool apply(
        Tet& t,
        Eigen::Vector4d& b,
        const bool forward,
        std::vector<const Pair*>* used = nullptr) const
    {
        return apply_with(
            t,
            forward,
            used,
            [&](const Pair& p, Tet& tt, const bool f) { p.map(tt, b, f); });
    }
    /// apply(), exactly, the point carried at `terms` doubles (Pair::map_q).
    bool apply_q(
        Tet& t,
        QBary& b,
        const bool forward,
        const size_t terms,
        std::vector<const Pair*>* used = nullptr) const
    {
        return apply_with(t, forward, used, [&](const Pair& p, Tet& tt, const bool f) {
            p.map_q(tt, b, f, terms);
        });
    }
    /// apply() in double-doubles (Pair::map_dd): 1 if a pair mapped the point, 0 if none did,
    /// -1 if one could not decide a step (t and b then as they were: map the point exactly).
    int apply_dd(Tet& t, DBary& b, const bool forward) const
    {
        const Tet t0 = t;
        const DBary b0 = b;
        bool mapped = false;
        const auto undo = [&]() {
            t = t0;
            b = b0;
            return -1;
        };
        if (!forward) {
            for (Vid& v : t) {
                if (const auto it = rename.find(v); it != rename.end()) v = it->second;
            }
            for (auto p = pairs.rbegin(); p != pairs.rend(); ++p) {
                if ((*p)->has(t, false)) {
                    if (!(*p)->map_dd(t, b, false)) return undo();
                    mapped = true;
                }
            }
            return mapped ? 1 : 0;
        }
        for (const auto& p : pairs) {
            if (p->has(t, true)) {
                if (!p->map_dd(t, b, true)) return undo();
                mapped = true;
            }
        }
        for (Vid& v : t) {
            for (const auto& [real, name] : rename) {
                if (v == name) v = real;
            }
        }
        return mapped ? 1 : 0;
    }
    template <typename Step>
    bool apply_with(Tet& t, const bool forward, std::vector<const Pair*>* used, const Step& step)
        const
    {
        bool mapped = false;
        if (!forward) {
            for (Vid& v : t) {
                if (const auto it = rename.find(v); it != rename.end()) v = it->second;
            }
            for (auto p = pairs.rbegin(); p != pairs.rend(); ++p) {
                if ((*p)->has(t, false)) {
                    step(**p, t, false);
                    mapped = true;
                    if (used) used->push_back(p->get());
                }
            }
            return mapped;
        }
        for (const auto& p : pairs) {
            if (p->has(t, true)) {
                step(*p, t, true);
                mapped = true;
                if (used) used->push_back(p.get());
            }
        }
        for (Vid& v : t) {
            for (const auto& [real, name] : rename) {
                if (v == name) v = real;
            }
        }
        return mapped;
    }
};

namespace {

using Pair = VolumeMap::OpMap::Pair;

/// The radial map between two star-shaped patches: a point leaves its patch along the ray from
/// the centre, crosses to the other patch's boundary by the boundary map -- the same face and
/// coordinates on a fixed face, the cap map on the others -- and comes back in along the ray
/// from the other centre, as far in as it was.
struct RadialPair : Pair
{
    std::shared_ptr<StarPatch> Sb, Sa;
    Faces fixed;
    CapFn cap;
    /// Whether doubles may evaluate it: both patches at doubles, their centres doubles, and
    /// their tets and cones well shaped (conditioning() at least 2^-20). Else, and wherever
    /// the doubles cannot place a point (an exit off every face, a point in no tet but within
    /// a rounding), it is evaluated exactly: the point at its patch's exact positions, its
    /// exit, the crossing and the tet it lands in exactly, its coordinates rounded once.
    bool doubles = true;

    bool has(const Tet& t, const bool forward) const override
    {
        return (forward ? Sb : Sa)->index_of(t).has_value();
    }
    void map(Tet& t, Eigen::Vector4d& b, const bool forward) const override
    {
        const StarPatch& S1 = forward ? *Sb : *Sa;
        const StarPatch& S2 = forward ? *Sa : *Sb;
        const Tet& tt = S1.tets()[*S1.index_of(t)];
        if (doubles) {
            Eigen::Vector3d X = Eigen::Vector3d::Zero();
            for (int k = 0; k < 4; ++k) X += b[index_in(t, tt[k])] * S1.positions()[tt[k]];
            double exit_min = 0;
            const StarPatch::Exit ex = S1.exit(X, &exit_min);
            if (exit_min >= 0) {
                const Tri& f = S1.faces()[ex.face];
                Eigen::Vector3d q = Eigen::Vector3d::Zero();
                if (fixed.count(f)) {
                    for (int k = 0; k < 3; ++k) q += ex.w[k] * S2.positions()[f[k]];
                } else {
                    const auto [g, w] = cap(f, ex.w, forward);
                    for (int k = 0; k < 3; ++k) q += w[k] * S2.positions()[g[k]];
                }
                const Eigen::Vector3d Y = S2.centre() + ex.t * (q - S2.centre());
                bool held = false;
                const StarPatch::Located loc = S2.locate(Y, &held);
                if (held) {
                    t = S2.tets()[loc.tet];
                    b = loc.b;
                    return;
                }
            }
        }
        // Double-double middle tier before GMP: handles thin/unrounded pairs without rationals
        // whenever the output coordinates are proven accurate to within 1 double ulp.
        {
            DBary db;
            dd::Bounded sum(0.);
            bool valid = true;
            for (int k = 0; k < 4; ++k) {
                if (!std::isfinite(b[k])) valid = false;
                db[k] = dd::Bounded(std::max(b[k], 0.));
                sum = sum + db[k];
            }
            if (valid && sum.sign() > 0) {
                bool norm_ok = true;
                for (int k = 0; k < 4; ++k) {
                    if (!dd::divide(db[k], sum, db[k])) {
                        norm_ok = false;
                        break;
                    }
                }
                Tet td = t;
                if (norm_ok && map_dd(td, db, forward)) {
                    double max_err = 0;
                    for (int k = 0; k < 4; ++k) max_err = std::max(max_err, db[k].e);
                    if (max_err <= 0x1p-52) {
                        t = td;
                        for (int k = 0; k < 4; ++k) b[k] = std::max(0., db[k].v.hi);
                        const double bs = b.sum();
                        if (bs > 0) b /= bs;
                        return;
                    }
                }
            }
        }
        map_exact(S1, S2, tt, t, b, forward);
    }
    void map_exact(
        const StarPatch& S1,
        const StarPatch& S2,
        const Tet& tt,
        Tet& t,
        Eigen::Vector4d& b,
        const bool forward) const
    {
        QBary q = bary_q(b);
        exact_core(S1, S2, tt, t, q, forward);
        b = bary_d(q);
    }
    void map_q(Tet& t, QBary& b, const bool forward, const size_t terms) const override
    {
        const StarPatch& S1 = forward ? *Sb : *Sa;
        const StarPatch& S2 = forward ? *Sa : *Sb;
        const Tet& tt = S1.tets()[*S1.index_of(t)];
        if (doubles && QPointEq()(S1.exact_centre(), S2.exact_centre()) &&
            S2.index_of(tt).has_value() &&
            S1.positions()[tt[0]] == S2.positions()[tt[0]] &&
            S1.positions()[tt[1]] == S2.positions()[tt[1]] &&
            S1.positions()[tt[2]] == S2.positions()[tt[2]] &&
            S1.positions()[tt[3]] == S2.positions()[tt[3]]) {
            Eigen::Vector3d Xd = Eigen::Vector3d::Zero();
            for (int k = 0; k < 4; ++k) {
                Xd += std::max(0.0, b[index_in(t, tt[k])].to_double()) * S1.positions()[tt[k]];
            }
            const double scale =
                std::max({1.0, Xd.cwiseAbs().maxCoeff(), S1.centre().cwiseAbs().maxCoeff()});
            if ((Xd - S1.centre()).norm() > 1e-3 * scale) {
                double exit_min = 0;
                const StarPatch::Exit ex = S1.exit(Xd, &exit_min);
                if (exit_min > 1e-2) {
                    const Tri& f = S1.faces()[ex.face];
                    if (fixed.count(f) &&
                        S1.positions()[f[0]] == S2.positions()[f[0]] &&
                        S1.positions()[f[1]] == S2.positions()[f[1]] &&
                        S1.positions()[f[2]] == S2.positions()[f[2]]) {
                        round_bary(b, terms);
                        return;
                    }
                }
            }
        }
        exact_core(S1, S2, tt, t, b, forward);
        round_bary(b, terms);
    }
    bool map_dd(Tet& t, DBary& b, const bool forward) const override
    {
        const StarPatch& S1 = forward ? *Sb : *Sa;
        const StarPatch& S2 = forward ? *Sa : *Sb;
        const Tet& tt = S1.tets()[*S1.index_of(t)];
        // the point, from the first corner (its coordinates sum to 1 exactly)
        std::array<dd::Point, 4> c;
        for (int k = 0; k < 4; ++k) c[k] = S1.dd_exact(tt[k]);
        dd::Point X = c[0];
        for (int k = 1; k < 4; ++k) X = X + b[index_in(t, tt[k])] * (c[k] - c[0]);
        const auto ex = S1.exit_dd(X);
        if (!ex) return false;
        const Tri& f = S1.faces()[ex->face];
        const bool is_fixed = fixed.count(f) > 0;
        std::optional<DFacePoint> across;
        if (!is_fixed) {
            // across the cap, by its map in double-doubles where it has one
            if (cap.dd) across = cap.dd(f, ex->w, forward);
            if (!across) return false;
        }
        if (is_fixed && S1.same_centre(S2) && S2.index_of(tt).has_value() &&
            S1.same_position(f[0], S2) && S1.same_position(f[1], S2) && S1.same_position(f[2], S2) &&
            S1.same_position(tt[0], S2) && S1.same_position(tt[1], S2) &&
            S1.same_position(tt[2], S2) && S1.same_position(tt[3], S2)) {
            // the identity on the cone over a face that stays, from a centre that stays
            return true;
        }
        // the exit point on the same face after with the same coordinates, or across the cap;
        // as far in
        const Tri& g = is_fixed ? f : across->first;
        const DW& wg = is_fixed ? ex->w : across->second;
        const dd::Point g0 = S2.dd_exact(g[0]);
        const dd::Point q = g0 + wg[1] * (S2.dd_exact(g[1]) - g0) + wg[2] * (S2.dd_exact(g[2]) - g0);
        const dd::Point& s2 = S2.dd_centre();
        const dd::Point Y = s2 + ex->t * (q - s2);
        const auto loc = S2.locate_dd(Y);
        if (!loc) return false;
        t = S2.tets()[loc->first];
        b = loc->second;
        return true;
    }
    /// X (in S1's space, in the patch) through the radial map, exactly: its image in S2's space.
    QPoint image_of(const StarPatch& S1, const StarPatch& S2, const QPoint& X, const bool forward) const
    {
        using Q = wmtk::Rational;
        StarPatch::ExactExit ex;
        try {
            ex = S1.exit(X);
        } catch (const std::runtime_error&) {
            throw Fail("radial: a point out of its patch");
        }
        const Tri& f = S1.faces()[ex.face];
        std::array<QPoint, 3> qc;
        std::array<const QPoint*, 3> qp;
        std::array<Q, 3> qw;
        if (fixed.count(f)) {
            for (int k = 0; k < 3; ++k) {
                qc[k] = S2.exact(f[k]);
                qw[k] = ex.w[k];
            }
        } else if (cap.q) {
            const auto [g, w2] = cap.q(f, ex.w, forward);
            for (int k = 0; k < 3; ++k) {
                qc[k] = S2.exact(g[k]);
                qw[k] = w2[k].get_sign() < 0 ? Q(0.) : w2[k];
            }
        } else {
            const Eigen::Vector3d wd(ex.w[0].to_double(), ex.w[1].to_double(), ex.w[2].to_double());
            const auto [g, w2] = cap(f, wd, forward);
            for (int k = 0; k < 3; ++k) {
                qc[k] = S2.exact(g[k]);
                qw[k] = Q(std::max(w2[k], 0.));
            }
        }
        for (int k = 0; k < 3; ++k) qp[k] = &qc[k];
        const QPoint q = q_combine(qw, qp);
        const QPoint& s2 = S2.exact_centre();
        QPoint Y;
        for (int d = 0; d < 3; ++d) Y[d] = s2[d] + ex.t * (q[d] - s2[d]);
        return Y;
    }
    void map_pieces(std::vector<Piece>& pieces, const bool forward, PieceContext& ctx) const override
    {
        const StarPatch& S1 = forward ? *Sb : *Sa;
        const StarPatch& S2 = forward ? *Sa : *Sb;
        const int side1 = forward ? 0 : 1, side2 = 1 - side1;
        const auto name1 = [&](const PieceVertex& v) { return ctx.id_of(this, side1, v.x); };
        const auto name2 = [&](const PieceVertex& v) { return ctx.id_of(this, side2 + 2, v.x); };
        // per boundary face of S1, the pieces of it the map is affine on (the cap's cells on a
        // face that is not fixed), lifted to S1's space; the cones from the centre over them
        const QPoint& s1 = S1.exact_centre();
        const bool same_centre = QPointEq()(s1, S2.exact_centre());
        struct Cell
        {
            std::vector<QPoint> P; // the polygon on the face, in S1's space
            std::vector<int> sg;
            std::pair<Eigen::Vector3d, Eigen::Vector3d> box;
            bool identity = false;
        };
        // the cone over a polygon on face f (its corners in f's coordinates)
        const auto make_cell = [&](const std::array<QPoint, 3>& corner, const std::vector<QW>& poly, const bool identity) {
            Cell c;
            c.identity = identity;
            QPoint mid = {{Rat(0.), Rat(0.), Rat(0.)}};
            for (const QW& w : poly) {
                QPoint x = {{Rat(0.), Rat(0.), Rat(0.)}};
                for (int i = 0; i < 3; ++i) {
                    for (int d = 0; d < 3; ++d) x[d] = x[d] + w[i] * corner[i][d];
                }
                for (int d = 0; d < 3; ++d) mid[d] = mid[d] + x[d];
                c.P.push_back(std::move(x));
            }
            const Rat n(double(poly.size()));
            for (int d = 0; d < 3; ++d) mid[d] = mid[d] / n;
            QPoint inside;
            for (int d = 0; d < 3; ++d) inside[d] = (s1[d] + mid[d]) * Rat(0.5);
            c.sg.resize(c.P.size(), 0);
            for (size_t i = 0; i < c.P.size(); ++i) {
                c.sg[i] = exact_det_sign(s1, c.P[i], c.P[(i + 1) % c.P.size()], inside);
            }
            std::vector<PieceVertex> pv;
            pv.reserve(c.P.size() + 1);
            for (const auto& x : c.P) pv.push_back(PieceVertex{0, QBary{}, x});
            pv.push_back(PieceVertex{0, QBary{}, s1});
            c.box = box_of(pv);
            return c;
        };
        // per boundary face: the cone over it, and -- built only when a piece meets that cone --
        // the cones over the cap's cells on it, where the map is affine
        struct FaceCone
        {
            Tri f;
            std::array<QPoint, 3> corner;
            Cell whole;
            bool split = false; // the cap's cells are needed (a face that is not fixed)
            bool built = false;
            std::vector<Cell> parts;
        };
        std::vector<FaceCone> faces;
        const std::vector<QW> whole_face = {QW{{Rat(1.), Rat(0.), Rat(0.)}}, QW{{Rat(0.), Rat(1.), Rat(0.)}},
                                            QW{{Rat(0.), Rat(0.), Rat(1.)}}};
        for (size_t k = 0; k < S1.faces().size(); ++k) {
            FaceCone fc;
            fc.f = S1.faces()[k];
            const bool is_fixed = fixed.count(fc.f) > 0;
            const bool id_face = same_centre && is_fixed &&
                                 QPointEq()(S1.exact(fc.f[0]), S2.exact(fc.f[0])) &&
                                 QPointEq()(S1.exact(fc.f[1]), S2.exact(fc.f[1])) &&
                                 QPointEq()(S1.exact(fc.f[2]), S2.exact(fc.f[2]));
            fc.corner = {{S1.exact(fc.f[0]), S1.exact(fc.f[1]), S1.exact(fc.f[2])}};
            fc.whole = make_cell(fc.corner, whole_face, id_face);
            fc.split = !is_fixed && bool(cap.cells);
            faces.push_back(std::move(fc));
        }
        const auto parts_of = [&](FaceCone& fc) -> const std::vector<Cell>& {
            if (!fc.built) {
                for (const auto& poly : cap.cells(fc.f, forward)) fc.parts.push_back(make_cell(fc.corner, poly, false));
                fc.built = true;
            }
            return fc.parts;
        };
        const auto clip_cell = [&](std::vector<PieceVertex> sub, const Cell& c) {
            for (size_t i = 0; i < c.P.size() && !sub.empty(); ++i) {
                if (c.sg[i] == 0) continue; // a repeated corner
                sub = clip_plane(sub, s1, c.P[i], c.P[(i + 1) % c.P.size()], c.sg[i], name1);
            }
            return sub;
        };
        const size_t n2 = S2.tets().size();
        std::vector<std::array<QPoint, 4>> s2_q(n2);
        std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> s2_box(n2);
        for (size_t t = 0; t < n2; ++t) {
            const Tet& t2 = S2.tets()[t];
            s2_q[t] = {{S2.exact(t2[0]), S2.exact(t2[1]), S2.exact(t2[2]), S2.exact(t2[3])}};
            std::vector<PieceVertex> tb;
            tb.reserve(4);
            for (const auto& x : s2_q[t]) tb.push_back(PieceVertex{0, QBary{}, x});
            s2_box[t] = box_of(tb);
        }
        std::unordered_map<uint32_t, QPoint> image; // by vertex id
        std::unordered_map<uint64_t, QBary> bary_cache; // by vertex id and tet of S2
        std::vector<std::optional<QTetFrame>> s2_frame(S2.tets().size());
        std::vector<Piece> out;
        for (Piece& pc : pieces) {
            const Tet& tt = S1.tets()[*S1.index_of(pc.t)];
            const std::array<QPoint, 4> corners = {{S1.exact(tt[0]), S1.exact(tt[1]), S1.exact(tt[2]), S1.exact(tt[3])}};
            const std::array<const QPoint*, 4> cp = {{&corners[0], &corners[1], &corners[2], &corners[3]}};
            for (auto& v : pc.v) {
                std::array<Rat, 4> w;
                for (int k = 0; k < 4; ++k) w[k] = v.b[index_in(pc.t, tt[k])];
                v.x = q_combine(w, cp);
                ctx.seed(this, side1, v.x, v.id);
            }
            const auto pbox = box_of(pc.v);
            // Fast path: if pc meets no non-identity cone, its image is Y == X identically with
            // zero S1 cone cuts (and zero S2 tet cuts when tt itself is unchanged in S2).
            if (same_centre) {
                bool hits_moving = false;
                for (const FaceCone& fc : faces) {
                    if (fc.whole.identity || !boxes_meet(pbox, fc.whole.box)) continue;
                    if (!clip_cell(pc.v, fc.whole).empty()) {
                        hits_moving = true;
                        break;
                    }
                }
                if (!hits_moving) {
                    if (const auto idx2 = S2.index_of(tt)) {
                        const Tet& t2 = S2.tets()[*idx2];
                        if (QPointEq()(S1.exact(t2[0]), S2.exact(t2[0])) &&
                            QPointEq()(S1.exact(t2[1]), S2.exact(t2[1])) &&
                            QPointEq()(S1.exact(t2[2]), S2.exact(t2[2])) &&
                            QPointEq()(S1.exact(t2[3]), S2.exact(t2[3]))) {
                            Piece q{t2, pc.v, pc.poly};
                            for (auto& v : q.v) {
                                QBary nb;
                                for (int k = 0; k < 4; ++k) nb[k] = v.b[index_in(pc.t, t2[k])];
                                v.b = std::move(nb);
                                ctx.seed(this, side2 + 2, v.x, v.id);
                            }
                            out.push_back(std::move(q));
                            continue;
                        }
                    }
                    for (const auto& v : pc.v) ctx.seed(this, side2 + 2, v.x, v.id);
                    for (size_t ti = 0; ti < n2; ++ti) {
                        if (!boxes_meet(pbox, s2_box[ti])) continue;
                        const auto& q2 = s2_q[ti];
                        auto in = clip_tet(pc.v, {{&q2[0], &q2[1], &q2[2], &q2[3]}}, name2);
                        if (in.empty()) continue;
                        for (auto& v : in) {
                            const uint64_t bkey = (uint64_t(v.id) << 20) ^ uint64_t(ti);
                            auto it = bary_cache.find(bkey);
                            if (it == bary_cache.end()) {
                                if (!s2_frame[ti]) s2_frame[ti] = q_frame(q2[0], q2[1], q2[2], q2[3]);
                                if (s2_frame[ti]->flat) throw Fail("radial: a flat tet");
                                it = bary_cache.emplace(bkey, q_barycentric(*s2_frame[ti], v.x)).first;
                            }
                            v.b = it->second;
                        }
                        out.push_back(Piece{S2.tets()[ti], std::move(in), pc.poly});
                    }
                    continue;
                }
            }
            // the piece's parts: in each face's cone, then in each of the cap's cells there
            std::vector<std::pair<std::vector<PieceVertex>, const Cell*>> parts;
            for (FaceCone& fc : faces) {
                if (!boxes_meet(pbox, fc.whole.box)) continue;
                auto in_cone = clip_cell(pc.v, fc.whole);
                if (in_cone.empty()) continue;
                if (!fc.split) {
                    parts.emplace_back(std::move(in_cone), &fc.whole);
                    continue;
                }
                const auto cbox = box_of(in_cone);
                for (const Cell& c : parts_of(fc)) {
                    if (!boxes_meet(cbox, c.box)) continue;
                    auto in_cell = clip_cell(in_cone, c);
                    if (!in_cell.empty()) parts.emplace_back(std::move(in_cell), &c);
                }
            }
            for (auto& [sub, cp_] : parts) {
                const Cell& c = *cp_;
                // the cell's piece mapped: each vertex by the point map, once
                std::vector<PieceVertex> img;
                img.reserve(sub.size());
                for (const auto& v : sub) {
                    auto it = image.find(v.id);
                    if (it == image.end()) {
                        QPoint Y;
                        if (c.identity) {
                            Y = v.x;
                        } else {
                            try {
                                Y = image_of(S1, S2, v.x, forward);
                            } catch (const std::runtime_error&) {
                                throw Fail("radial: a vertex out of its patch");
                            }
                        }
                        it = image.emplace(v.id, std::move(Y)).first;
                        ctx.seed(this, side2 + 2, it->second, v.id);
                    }
                    img.push_back(PieceVertex{v.id, QBary{}, it->second});
                }
                // If the mapped corners of a >3-gon bend slightly across two surface-chart boundary
                // walls, split `sub` on its exact coplanar corners before 3D tet clipping so every
                // clipped polygon lies in a single exact plane.
                bool img_coplanar = true;
                for (size_t k2 = 3; k2 < img.size() && img_coplanar; ++k2) {
                    if (qdet(img[0].x, img[1].x, img[2].x, img[k2].x).get_sign() != 0) {
                        img_coplanar = false;
                    }
                }
                std::vector<std::vector<PieceVertex>> imgs;
                if (img_coplanar) {
                    imgs.push_back(std::move(img));
                } else {
                    std::vector<uint32_t> order(sub.size());
                    for (size_t k2 = 0; k2 < sub.size(); ++k2) order[k2] = uint32_t(k2);
                    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                        return sub[a].id < sub[b].id;
                    });
                    std::vector<uint32_t> rank_of(sub.size());
                    std::vector<QPoint> rank_pos(sub.size());
                    std::vector<PieceVertex> rank_img(sub.size());
                    for (size_t r = 0; r < sub.size(); ++r) {
                        rank_of[order[r]] = uint32_t(r);
                        rank_pos[r] = sub[order[r]].x;
                        rank_img[r] = img[order[r]];
                    }
                    std::vector<uint32_t> loop(sub.size());
                    for (size_t k2 = 0; k2 < sub.size(); ++k2) loop[k2] = rank_of[k2];
                    for (const auto& tri : triangulate_convex(std::move(loop), rank_pos)) {
                        imgs.push_back({rank_img[tri[0]], rank_img[tri[1]], rank_img[tri[2]]});
                    }
                }
                // and cut by S2's tets
                for (const auto& im : imgs) {
                    const auto ibox = box_of(im);
                    for (size_t ti = 0; ti < n2; ++ti) {
                        if (!boxes_meet(ibox, s2_box[ti])) continue;
                        const auto& q2 = s2_q[ti];
                        auto in = clip_tet(im, {{&q2[0], &q2[1], &q2[2], &q2[3]}}, name2);
                        if (in.empty()) continue;
                        for (auto& v : in) {
                            // a vertex's coordinates in a tet once, however many pieces share it
                            const uint64_t key = (uint64_t(v.id) << 20) ^ uint64_t(ti);
                            auto it = bary_cache.find(key);
                            if (it == bary_cache.end()) {
                                if (!s2_frame[ti]) s2_frame[ti] = q_frame(q2[0], q2[1], q2[2], q2[3]);
                                if (s2_frame[ti]->flat) throw Fail("radial: a flat tet");
                                it = bary_cache.emplace(key, q_barycentric(*s2_frame[ti], v.x)).first;
                            }
                            v.b = it->second;
                        }
                        out.push_back(Piece{S2.tets()[ti], std::move(in), pc.poly});
                    }
                }
            }
        }
        pieces = std::move(out);
    }
    /// The radial map exactly: (t, b), b exact in t's order, to the tet of S2 holding the image
    /// and its exact coordinates; across the cap by the cap map's exact form where it has one.
    void exact_core(
        const StarPatch& S1,
        const StarPatch& S2,
        const Tet& tt,
        Tet& t,
        QBary& b,
        const bool forward) const
    {
        using Q = wmtk::Rational;
        std::array<Q, 4> w;
        std::array<QPoint, 4> corners;
        std::array<const QPoint*, 4> cp;
        for (int k = 0; k < 4; ++k) {
            w[k] = b[index_in(t, tt[k])];
            if (w[k].get_sign() < 0) w[k] = Q(0.);
            corners[k] = S1.exact(tt[k]);
            cp[k] = &corners[k];
        }
        const QPoint X = q_combine(w, cp);
        if (QPointEq()(S1.exact_centre(), S2.exact_centre()) && S2.index_of(tt).has_value() &&
            QPointEq()(S1.exact(tt[0]), S2.exact(tt[0])) &&
            QPointEq()(S1.exact(tt[1]), S2.exact(tt[1])) &&
            QPointEq()(S1.exact(tt[2]), S2.exact(tt[2])) &&
            QPointEq()(S1.exact(tt[3]), S2.exact(tt[3]))) {
            StarPatch::ExactExit ex;
            try {
                ex = S1.exit(X);
            } catch (const std::runtime_error&) {
                throw Fail("radial: a point out of its patch");
            }
            const Tri& f = S1.faces()[ex.face];
            if (fixed.count(f) &&
                QPointEq()(S1.exact(f[0]), S2.exact(f[0])) &&
                QPointEq()(S1.exact(f[1]), S2.exact(f[1])) &&
                QPointEq()(S1.exact(f[2]), S2.exact(f[2]))) {
                return;
            }
        }
        const QPoint Y = image_of(S1, S2, X, forward);
        const auto loc = S2.locate_exact(Y);
        if (!loc) throw Fail("radial: an image out of its patch");
        t = S2.tets()[loc->first];
        b = loc->second;
    }
    size_t bytes() const override
    {
        // a std::set node: the face and about four pointers
        return sizeof(*this) + Sb->bytes() + (Sa != Sb ? Sa->bytes() : 0) + fixed.size() * 48;
    }
};

/// An edge or face split at a point m of it, which changes nothing in space: done on barycentric
/// coordinates alone (a point's piece is the one replacing the corner of the split simplex it is
/// nearest the opposite of).
struct SplitPair : Pair
{
    std::map<Tet, Tet> removed, split; // by sorted vertices
    std::vector<Vid> common;
    Vid m = 0;

    bool has(const Tet& t, const bool forward) const override
    {
        return (forward ? removed : split).count(sorted(t)) > 0;
    }
    void map(Tet& t, Eigen::Vector4d& b, const bool forward) const override
    {
        std::map<Vid, double> lam;
        for (int k = 0; k < 4; ++k) lam[t[k]] = b[k];
        const auto in_common = [this](Vid v) {
            return std::find(common.begin(), common.end(), v) != common.end();
        };
        std::map<Vid, double> nb;
        Tet nt;
        if (forward) {
            Vid lo = common[0];
            for (const Vid v : common) {
                if (lam[v] < lam[lo]) lo = v;
            }
            nt = t;
            std::replace(nt.begin(), nt.end(), lo, m);
            for (const Vid v : t) {
                if (v != lo) nb[v] = lam[v] - (in_common(v) ? lam[lo] : 0);
            }
            nb[m] = double(common.size()) * lam[lo];
            nt = split.at(sorted(nt));
        } else {
            const double share = lam[m] / double(common.size());
            std::set<Vid> want;
            for (const Vid v : t) {
                if (v != m) want.insert(v);
            }
            for (const Vid v : common) want.insert(v);
            const auto it = std::find_if(removed.begin(), removed.end(), [&](const auto& kv) {
                return std::set<Vid>(kv.first.begin(), kv.first.end()) == want;
            });
            if (it == removed.end()) throw Fail("split: no tet to unsplit into");
            nt = it->second;
            for (const Vid v : nt) nb[v] = (lam.count(v) ? lam[v] : 0) + (in_common(v) ? share : 0);
        }
        for (int k = 0; k < 4; ++k) b[k] = nb[nt[k]];
        t = nt;
    }
    void map_pieces(std::vector<Piece>& pieces, const bool forward, PieceContext& ctx) const override
    {
        const auto in_common = [this](Vid v) {
            return std::find(common.begin(), common.end(), v) != common.end();
        };
        const Rat n_common = Rat(double(common.size()));
        std::vector<Piece> out;
        for (Piece& pc : pieces) {
            // a cut's vertex named by its canonical non-zero (Vid, Rat) barycentric support, so
            // two tets sharing a face or edge name the same cut point identically
            const auto name = [&](const PieceVertex& v) {
                return ctx.id_of_bary(this, forward ? 4 : 5, pc.t, v.b); // NOLINT
            };
            if (!forward) {
                // back: one tet into its parent, affine
                const Vid mv = m;
                std::set<Vid> want;
                for (const Vid v : pc.t) {
                    if (v != mv) want.insert(v);
                }
                for (const Vid v : common) want.insert(v);
                const auto it = std::find_if(removed.begin(), removed.end(), [&](const auto& kv) {
                    return std::set<Vid>(kv.first.begin(), kv.first.end()) == want;
                });
                if (it == removed.end()) throw Fail("split: no tet to unsplit into");
                const Tet nt = it->second;
                Piece q{nt, {}, pc.poly};
                for (const auto& v : pc.v) {
                    std::map<Vid, Rat> lam;
                    for (int k = 0; k < 4; ++k) lam[pc.t[k]] = v.b[k];
                    const Rat share = lam[mv] / n_common;
                    PieceVertex w{v.id, QBary{}, v.x};
                    for (int k = 0; k < 4; ++k) {
                        Rat x = lam.count(nt[k]) ? lam[nt[k]] : Rat(0.);
                        if (in_common(nt[k])) x = x + share;
                        w.b[k] = x;
                    }
                    q.v.push_back(std::move(w));
                }
                out.push_back(std::move(q));
                continue;
            }
            // forward: the cell of each corner u of the split simplex -- where its coordinate
            // is the smallest of theirs (ties to the first, as map() takes them) -- into the
            // tet replacing u by m
            for (size_t iu = 0; iu < common.size(); ++iu) {
                const Vid u = common[iu];
                std::vector<PieceVertex> sub = pc.v;
                for (size_t iv = 0; iv < common.size() && !sub.empty(); ++iv) {
                    if (iv == iu) continue;
                    const Vid v = common[iv];
                    std::vector<Rat> val;
                    for (const auto& pv : sub) val.push_back(pv.b[index_in(pc.t, v)] - pv.b[index_in(pc.t, u)]);
                    sub = clip_half(sub, val, iu < iv ? 1 : -1, name);
                }
                if (sub.empty()) continue;
                Tet nt = pc.t;
                std::replace(nt.begin(), nt.end(), u, m);
                nt = split.at(sorted(nt));
                Piece q{nt, {}, pc.poly};
                for (const auto& v : sub) {
                    std::map<Vid, Rat> lam;
                    for (int k = 0; k < 4; ++k) lam[pc.t[k]] = v.b[k];
                    PieceVertex w{v.id, QBary{}, v.x};
                    for (int k = 0; k < 4; ++k) {
                        const Vid x = nt[k];
                        if (x == m) {
                            w.b[k] = n_common * lam[u];
                        } else {
                            w.b[k] = in_common(x) ? lam[x] - lam[u] : lam[x];
                        }
                    }
                    q.v.push_back(std::move(w));
                }
                out.push_back(std::move(q));
            }
        }
        pieces = std::move(out);
    }
    bool map_dd(Tet& t, DBary& b, const bool forward) const override
    {
        // as map_q(), in double-doubles; the smallest of the common corners' coordinates only
        // where the bounds tell it
        std::map<Vid, dd::Bounded> lam;
        for (int k = 0; k < 4; ++k) lam[t[k]] = b[k];
        const auto in_common = [this](Vid v) {
            return std::find(common.begin(), common.end(), v) != common.end();
        };
        std::map<Vid, dd::Bounded> nb;
        Tet nt;
        const dd::Bounded n_common(double(common.size()));
        if (forward) {
            Vid lo = common[0];
            for (const Vid v : common) {
                if (v == lo) continue;
                const int s = (lam[v] - lam[lo]).sign();
                if (s == 0) return false; // a tie or too close to tell
                if (s < 0) lo = v;
            }
            nt = t;
            std::replace(nt.begin(), nt.end(), lo, m);
            for (const Vid v : t) {
                if (v != lo) nb[v] = in_common(v) ? lam[v] - lam[lo] : lam[v];
            }
            nb[m] = n_common * lam[lo];
            const auto it = split.find(sorted(nt));
            if (it == split.end()) return false;
            nt = it->second;
        } else {
            dd::Bounded share;
            if (!dd::divide(lam[m], n_common, share)) return false;
            std::set<Vid> want;
            for (const Vid v : t) {
                if (v != m) want.insert(v);
            }
            for (const Vid v : common) want.insert(v);
            const auto it = std::find_if(removed.begin(), removed.end(), [&](const auto& kv) {
                return std::set<Vid>(kv.first.begin(), kv.first.end()) == want;
            });
            if (it == removed.end()) return false;
            nt = it->second;
            for (const Vid v : nt) {
                dd::Bounded x = lam.count(v) ? lam[v] : dd::Bounded(0.);
                if (in_common(v)) x = x + share;
                nb[v] = x;
            }
        }
        for (int k = 0; k < 4; ++k) b[k] = nb[nt[k]];
        t = nt;
        return true;
    }
    void map_q(Tet& t, QBary& b, const bool forward, const size_t terms) const override
    {
        // as map(), in rationals: it only moves shares of coordinates around, exactly
        std::map<Vid, Rat> lam;
        for (int k = 0; k < 4; ++k) lam[t[k]] = b[k];
        const auto in_common = [this](Vid v) {
            return std::find(common.begin(), common.end(), v) != common.end();
        };
        std::map<Vid, Rat> nb;
        Tet nt;
        const Rat n_common = Rat(double(common.size()));
        if (forward) {
            Vid lo = common[0];
            for (const Vid v : common) {
                if (lam[v] < lam[lo]) lo = v;
            }
            nt = t;
            std::replace(nt.begin(), nt.end(), lo, m);
            for (const Vid v : t) {
                if (v != lo) nb[v] = in_common(v) ? lam[v] - lam[lo] : lam[v];
            }
            nb[m] = n_common * lam[lo];
            nt = split.at(sorted(nt));
        } else {
            const Rat share = lam[m] / n_common;
            std::set<Vid> want;
            for (const Vid v : t) {
                if (v != m) want.insert(v);
            }
            for (const Vid v : common) want.insert(v);
            const auto it = std::find_if(removed.begin(), removed.end(), [&](const auto& kv) {
                return std::set<Vid>(kv.first.begin(), kv.first.end()) == want;
            });
            if (it == removed.end()) throw Fail("split: no tet to unsplit into");
            nt = it->second;
            for (const Vid v : nt) {
                Rat x = lam.count(v) ? lam[v] : Rat(0.);
                if (in_common(v)) x = x + share;
                nb[v] = x;
            }
        }
        for (int k = 0; k < 4; ++k) b[k] = nb[nt[k]];
        t = nt;
        round_bary(b, terms);
    }
    size_t bytes() const override
    {
        return sizeof(*this) + (removed.size() + split.size()) * 64 + common.size() * sizeof(Vid);
    }
};

/// One side of a collapse through the exact atlas (volume_atlas.hpp), the side's tets before
/// and after in the operation's naming: a point goes from its tet and coordinates to its exact
/// position, through the atlas in exact rationals, and is located exactly in the tet of the
/// other side holding its image. The atlas lays f_k out as the surface map's cell does, so a
/// point of a tracked face maps as the cell maps it, and the identity on the side's other faces.
struct AtlasPair : Pair
{
    std::shared_ptr<const atlas::CollapseAtlas> A;
    Tets Tb, Ta;
    std::map<Tet, size_t> kb, ka; // sorted -> index
    /// The operation's positions (the same before and after at every vertex of the side's tets
    /// after), exactly and rounded.
    std::vector<atlas::QVec> Pq;
    Positions P;
    /// The side's boundary before: for keeps_surface().
    volume::Faces boundary_before;

    bool has(const Tet& t, const bool forward) const override
    {
        return (forward ? kb : ka).count(sorted(t)) > 0;
    }
    void map(Tet& t, Eigen::Vector4d& b, const bool forward) const override
    {
        QBary q = bary_q(b);
        map_core(t, q, forward);
        b = bary_d(q);
    }
    void map_q(Tet& t, QBary& b, const bool forward, const size_t terms) const override
    {
        map_core(t, b, forward);
        round_bary(b, terms);
    }
    void map_pieces(std::vector<Piece>& pieces, const bool forward, PieceContext& ctx) const override
    {
        // affine on each of the atlas's tets on this side intersected with the preimage of each
        // of its tets on the other: cut in space by the first, in the parameter domain by the
        // second, then into this pair's tets on the other side
        const Tets& TB = forward ? A->before() : A->after();
        const Tets& TA = forward ? A->after() : A->before();
        const Tets& T2 = forward ? Ta : Tb;
        const auto& Xq = A->physical_exact();
        const auto& Uq = A->parameter_exact();
        const int side = forward ? 0 : 1;
        const auto name_x = [&](const PieceVertex& v) { return ctx.id_of(this, side, v.x); };
        const auto name_u = [&](const PieceVertex& v) { return ctx.id_of(this, side + 6, v.x); };
        const auto name_y = [&](const PieceVertex& v) { return ctx.id_of(this, side + 8, v.x); };
        const auto corners = [](const std::vector<atlas::QVec>& P, const Tet& t) {
            return std::array<const QPoint*, 4>{{&P[t[0]], &P[t[1]], &P[t[2]], &P[t[3]]}};
        };
        const auto box4 = [](const std::array<const QPoint*, 4>& c) {
            std::vector<PieceVertex> v;
            for (const QPoint* x : c) v.push_back(PieceVertex{0, QBary{}, *x});
            return box_of(v);
        };
        std::vector<Piece> out;
        for (Piece& pc : pieces) {
            for (auto& v : pc.v) {
                std::array<Rat, 4> w;
                std::array<const QPoint*, 4> cp;
                for (int k = 0; k < 4; ++k) {
                    w[k] = v.b[k];
                    cp[k] = &Pq[pc.t[k]];
                }
                v.x = q_combine(w, cp);
                ctx.seed(this, side, v.x, v.id);
            }
            const auto pbox = box_of(pc.v);
            for (const Tet& tb : TB) {
                const auto cb = corners(Xq, tb);
                if (!boxes_meet(pbox, box4(cb))) continue;
                auto sub = clip_tet(pc.v, cb, name_x);
                if (sub.empty()) continue;
                // into the parameter domain, affinely on tb
                const auto ub = corners(Uq, tb);
                std::vector<PieceVertex> par;
                for (const auto& v : sub) {
                    const auto l = q_barycentric(v.x, *cb[0], *cb[1], *cb[2], *cb[3]);
                    if (!l) throw Fail("atlas: a flat tet");
                    std::array<Rat, 4> w = *l;
                    const QPoint u = q_combine(w, ub);
                    ctx.seed(this, side + 6, u, v.id);
                    par.push_back(PieceVertex{v.id, QBary{}, u});
                }
                const auto ubox = box_of(par);
                for (const Tet& ta : TA) {
                    const auto ua = corners(Uq, ta);
                    if (!boxes_meet(ubox, box4(ua))) continue;
                    auto psub = clip_tet(par, ua, name_u);
                    if (psub.empty()) continue;
                    // back into space, affinely on ta
                    const auto ca = corners(Xq, ta);
                    std::vector<PieceVertex> img;
                    for (const auto& v : psub) {
                        const auto l = q_barycentric(v.x, *ua[0], *ua[1], *ua[2], *ua[3]);
                        if (!l) throw Fail("atlas: a flat parameter tet");
                        std::array<Rat, 4> w = *l;
                        const QPoint y = q_combine(w, ca);
                        ctx.seed(this, side + 8, y, v.id);
                        img.push_back(PieceVertex{v.id, QBary{}, y});
                    }
                    const auto ibox = box_of(img);
                    for (const Tet& t2 : T2) {
                        const auto c2 = corners(Pq, t2);
                        if (!boxes_meet(ibox, box4(c2))) continue;
                        auto in = clip_tet(img, c2, name_y);
                        if (in.empty()) continue;
                        for (auto& v : in) {
                            const auto l = q_barycentric(v.x, *c2[0], *c2[1], *c2[2], *c2[3]);
                            if (!l) throw Fail("atlas: a flat tet after");
                            v.b = *l;
                        }
                        out.push_back(Piece{t2, std::move(in), pc.poly});
                    }
                }
            }
        }
        pieces = std::move(out);
    }
    void map_core(Tet& t, QBary& b, const bool forward) const
    {
        using atlas::Q;
        // the point, exactly
        std::array<Q, 4> w;
        Q sum(0.);
        for (int c = 0; c < 4; ++c) {
            w[c] = b[c].get_sign() < 0 ? Q(0.) : b[c];
            sum = sum + w[c];
        }
        if (sum.get_sign() <= 0) throw Fail("atlas: a point with no coordinates");
        atlas::QVec x = {{Q(0.), Q(0.), Q(0.)}};
        for (int c = 0; c < 4; ++c) {
            const Q wc = w[c] / sum;
            for (int d = 0; d < 3; ++d) x[d] = x[d] + wc * Pq[t[c]][d];
        }
        atlas::QVec y;
        const auto where = forward ? A->to_after_exact(x, &y) : A->to_before_exact(x, &y);
        if (where != atlas::CollapseAtlas::Where::mapped) throw Fail("atlas: a point of its patch not mapped");
        // the tet of the other side holding y, exactly
        const Tets& T2 = forward ? Ta : Tb;
        const Eigen::Vector3d yd(y[0].to_double(), y[1].to_double(), y[2].to_double());
        auto det = [](const atlas::QVec& a, const atlas::QVec& p1, const atlas::QVec& p2, const atlas::QVec& p3) {
            const Q x1 = p1[0] - a[0], y1 = p1[1] - a[1], z1 = p1[2] - a[2];
            const Q x2 = p2[0] - a[0], y2 = p2[1] - a[1], z2 = p2[2] - a[2];
            const Q x3 = p3[0] - a[0], y3 = p3[1] - a[1], z3 = p3[2] - a[2];
            return x1 * (y2 * z3 - y3 * z2) - y1 * (x2 * z3 - x3 * z2) + z1 * (x2 * y3 - x3 * y2);
        };
        // the tets whose box (grown past a rounding) holds y's rounding first: a candidate
        // filter; then every other
        for (int pass = 0; pass < 2; ++pass)
        for (const Tet& t2 : T2) {
            Eigen::Vector3d lo = P[t2[0]], hi = lo;
            for (int c = 1; c < 4; ++c) {
                lo = lo.cwiseMin(P[t2[c]]);
                hi = hi.cwiseMax(P[t2[c]]);
            }
            const double m = 1e-12 * ((hi - lo).maxCoeff() + hi.cwiseAbs().maxCoeff() + lo.cwiseAbs().maxCoeff());
            const bool in_box = !((yd.array() < lo.array() - m) || (yd.array() > hi.array() + m)).any();
            if (in_box != (pass == 0)) continue;
            const Q v = det(Pq[t2[0]], Pq[t2[1]], Pq[t2[2]], Pq[t2[3]]);
            if (v.get_sign() == 0) continue;
            std::array<Q, 4> l;
            bool in = true;
            for (int c = 0; c < 4 && in; ++c) {
                std::array<atlas::QVec, 4> q = {{Pq[t2[0]], Pq[t2[1]], Pq[t2[2]], Pq[t2[3]]}};
                q[c] = y;
                l[c] = det(q[0], q[1], q[2], q[3]) / v;
                in = l[c].get_sign() >= 0;
            }
            if (!in) continue;
            t = t2;
            for (int c = 0; c < 4; ++c) b[c] = l[c];
            return;
        }
        throw Fail("atlas: an image in no tet of the side");
    }
    size_t bytes() const override
    {
        const auto& R = A->report();
        // the atlas's tets and positions (exact ones about 4 numbers of 32 bytes per coordinate)
        return sizeof(*this) + (R.before_tets + R.after_tets) * 16 * 2 +
               A->physical().size() * (2 * 24 + 2 * 3 * 4 * 32) + (Tb.size() + Ta.size()) * 64 +
               Pq.size() * 3 * 64 + P.size() * 24;
    }
};

/// A surface map cell's corner of a face (its coordinates in the face, doubles summing to one to
/// a rounding) exactly, summing to one exactly: negatives cleared, the largest one minus the
/// others. Then the cell maps are affine in exact arithmetic, no division by a sum, and their
/// inverses exact.
QW canonical_corner(const Eigen::Vector3d& v)
{
    QW q;
    int m = 0;
    for (int k = 1; k < 3; ++k) {
        if (v[k] > v[m]) m = k;
    }
    Rat rest(0.);
    for (int k = 0; k < 3; ++k) {
        if (k == m) continue;
        q[k] = Rat(std::max(v[k], 0.));
        rest = rest + q[k];
    }
    q[m] = Rat(1.) - rest;
    return q;
}

/// The surface map's local maps of an operation, by face.
struct CellIndex
{
    std::vector<const SurfaceMap::Cell*> cells;
    std::map<uint64_t, std::vector<std::pair<size_t, size_t>>> index[2];
    std::vector<std::vector<std::array<QW, 3>>> sub_q[2];
    std::vector<std::vector<std::array<DW, 3>>> sub_dd[2];

    explicit CellIndex(
        std::vector<const SurfaceMap::Cell*> cs,
        const VolumeMap::Faces* faces = nullptr)
        : cells(std::move(cs))
    {
        for (int side = 0; side < 2; ++side) {
            sub_q[side].resize(cells.size());
            sub_dd[side].resize(cells.size());
            std::map<std::pair<Vid, Vid>, std::vector<std::pair<double, std::pair<Rat, Rat>>>>
                edge_splits;
            const auto* f_list =
                faces ? (side == 0 ? &faces->before : &faces->after) : nullptr;
            for (size_t c = 0; c < cells.size(); ++c) {
                const auto& fs = side == 0 ? cells[c]->before : cells[c]->after;
                sub_q[side][c].resize(fs.size());
                sub_dd[side][c].resize(fs.size());
                for (size_t p = 0; p < fs.size(); ++p) {
                    index[side][fs[p].fid].emplace_back(c, p);
                    const auto* tr =
                        f_list ? VolumeMap::Faces::by_fid(*f_list, fs[p].fid) : nullptr;
                    for (int k = 0; k < 3; ++k) {
                        const Eigen::Vector3d& v = fs[p].sub[k];
                        QW q = canonical_corner(v);
                        if (tr) {
                            int nz_idx[3] = {0, 0, 0};
                            int nnz = 0;
                            for (int j = 0; j < 3; ++j) {
                                if (q[j].get_sign() > 0) nz_idx[nnz++] = j;
                            }
                            if (nnz == 2) {
                                const int i0 = nz_idx[0], i1 = nz_idx[1];
                                const Vid u0 = tr->stored[i0], u1 = tr->stored[i1];
                                const Vid ulo = std::min(u0, u1), uhi = std::max(u0, u1);
                                const int ilo = (u0 == ulo) ? i0 : i1;
                                const int ihi = (u0 == ulo) ? i1 : i0;
                                const double wlo = std::max(v[ilo], 0.0);
                                auto& vec = edge_splits[{ulo, uhi}];
                                bool matched = false;
                                for (const auto& [wp, qp] : vec) {
                                    if (std::abs(wlo - wp) < 1e-11) {
                                        q = {{Rat(0.), Rat(0.), Rat(0.)}};
                                        q[ilo] = qp.first;
                                        q[ihi] = qp.second;
                                        matched = true;
                                        break;
                                    }
                                }
                                if (!matched) {
                                    vec.emplace_back(wlo, std::make_pair(q[ilo], q[ihi]));
                                }
                            }
                        }
                        sub_dd[side][c][p][k] = {{dd::of(q[0]), dd::of(q[1]), dd::of(q[2])}};
                        sub_q[side][c][p][k] = std::move(q);
                    }
                }
            }
        }
    }
    size_t bytes() const
    {
        size_t dd_faces = 0;
        for (int side = 0; side < 2; ++side) {
            for (const auto& v : sub_dd[side]) dd_faces += v.capacity();
        }
        return sizeof(*this) + cells.capacity() * sizeof(cells[0]) +
               (index[0].size() + index[1].size()) * 80 + dd_faces * sizeof(std::array<DW, 3>);
    }
    std::set<uint64_t> fids(const int side) const
    {
        std::set<uint64_t> f;
        for (const auto& [fid, _] : index[side]) f.insert(fid);
        return f;
    }
    /// A point of face `fid` (coordinates in its stored corner order) through the cell holding
    /// it: the face it lands on, and its coordinates there. A face no cell holds keeps both, as
    /// in the surface map, which moves only the points on its cells' faces: the operation's
    /// surface edits changed it at most by moving its corners -- a surface vertex collapsed into
    /// one off the surface is a move there, and one the surface map keeps barycentric has no cell.
    std::pair<uint64_t, Eigen::Vector3d>
    map(const uint64_t fid, const Eigen::Vector3d& bs, const bool forward) const
    {
        const int src = forward ? 0 : 1;
        const auto it = index[src].find(fid);
        if (it == index[src].end()) return {fid, bs};
        double best = -std::numeric_limits<double>::infinity();
        size_t bc = 0;
        Eigen::Vector2d q = Eigen::Vector2d::Zero();
        for (const auto& [c, p] : it->second) {
            const SurfaceMap::Face& piece = forward ? cells[c]->before[p] : cells[c]->after[p];
            Eigen::Matrix3d S;
            for (int k = 0; k < 3; ++k) S.col(k) = piece.sub[k];
            const Eigen::Vector3d lam = S.partialPivLu().solve(bs);
            if (lam.minCoeff() > best) {
                best = lam.minCoeff();
                bc = c;
                q = lam[0] * piece.uv[0] + lam[1] * piece.uv[1] + lam[2] * piece.uv[2];
            }
        }
        const auto& dst = forward ? cells[bc]->after : cells[bc]->before;
        best = -std::numeric_limits<double>::infinity();
        std::pair<uint64_t, Eigen::Vector3d> out{0, Eigen::Vector3d::Zero()};
        for (const SurfaceMap::Face& g : dst) {
            const Eigen::Vector2d a = g.uv[0], e1 = g.uv[1] - a, e2 = g.uv[2] - a;
            Eigen::Matrix2d M;
            M << e1, e2;
            const Eigen::Vector2d l12 = M.partialPivLu().solve(q - a);
            Eigen::Vector3d l(1 - l12.sum(), l12[0], l12[1]);
            if (!(l.minCoeff() > best)) continue;
            best = l.minCoeff();
            l = l.cwiseMax(0.);
            l /= l.sum();
            out = {g.fid, l[0] * g.sub[0] + l[1] * g.sub[1] + l[2] * g.sub[2]};
        }
        return out;
    }
    /// map(), exactly: the cells' sub-face corners and layouts taken as exact; the piece holding
    /// the point exactly (else the one it is nearest), the face after holding its image exactly.
    std::pair<uint64_t, QW> map_q(const uint64_t fid, const QW& bs, const bool forward) const
    {
        using Q = Rat;
        const int src = forward ? 0 : 1;
        const auto it = index[src].find(fid);
        if (it == index[src].end()) return {fid, bs};
        // 3x3 and 2x2 solves by Cramer's rule
        const auto det3 = [](const std::array<QW, 3>& c) {
            return c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1]) -
                   c[1][0] * (c[0][1] * c[2][2] - c[0][2] * c[2][1]) +
                   c[2][0] * (c[0][1] * c[1][2] - c[0][2] * c[1][1]);
        };
        std::optional<std::pair<size_t, std::array<Q, 2>>> best;
        Q best_min(0.);
        for (const auto& [c, p] : it->second) {
            const SurfaceMap::Face& piece = forward ? cells[c]->before[p] : cells[c]->after[p];
            const std::array<QW, 3>& S = sub_q[src][c][p];
            const Q D = det3(S);
            if (D.get_sign() == 0) continue;
            std::array<Q, 3> lam;
            for (int k = 0; k < 3; ++k) {
                std::array<QW, 3> Sk = S;
                Sk[k] = bs;
                lam[k] = det3(Sk) / D;
            }
            // homogeneous: the corners' doubles need not sum to one, and the image is scaled to
            // sum to one, so the coordinates are too -- which makes the map back the exact inverse
            {
                const Q sum = lam[0] + lam[1] + lam[2];
                if (sum.get_sign() == 0) continue;
                for (auto& l : lam) l = l / sum;
            }
            const Q mn = std::min({lam[0], lam[1], lam[2]});
            if (best && !(mn > best_min)) continue;
            std::array<Q, 2> q = {{Q(0.), Q(0.)}};
            for (int k = 0; k < 3; ++k) {
                for (int d = 0; d < 2; ++d) q[d] = q[d] + lam[k] * Q(piece.uv[k][d]);
            }
            best = std::make_pair(c, q);
            best_min = mn;
            if (mn.get_sign() >= 0) break;
        }
        if (!best) return {fid, bs};
        const int dst_side = 1 - src;
        const auto& dst = forward ? cells[best->first]->after : cells[best->first]->before;
        const std::array<Q, 2>& q = best->second;
        std::optional<std::pair<uint64_t, QW>> out;
        Q out_min(0.);
        for (size_t gi = 0; gi < dst.size(); ++gi) {
            const SurfaceMap::Face& g = dst[gi];
            const Q ax(g.uv[0][0]), ay(g.uv[0][1]);
            const Q e1x = Q(g.uv[1][0]) - ax, e1y = Q(g.uv[1][1]) - ay;
            const Q e2x = Q(g.uv[2][0]) - ax, e2y = Q(g.uv[2][1]) - ay;
            const Q D = e1x * e2y - e1y * e2x;
            if (D.get_sign() == 0) continue;
            const Q rx = q[0] - ax, ry = q[1] - ay;
            const Q l1 = (rx * e2y - ry * e2x) / D, l2 = (e1x * ry - e1y * rx) / D;
            const std::array<Q, 3> l = {{Q(1.) - l1 - l2, l1, l2}};
            const Q mn = std::min({l[0], l[1], l[2]});
            if (out && !(mn > out_min)) continue;
            QW w = {{Q(0.), Q(0.), Q(0.)}};
            for (int k = 0; k < 3; ++k) {
                const Q lk = l[k].get_sign() < 0 ? Q(0.) : l[k];
                const QW& gk = sub_q[dst_side][best->first][gi][k];
                for (int d = 0; d < 3; ++d) w[d] = w[d] + lk * gk[d];
            }
            const Q sum = w[0] + w[1] + w[2];
            for (auto& x : w) x = x / sum;
            out = std::make_pair(g.fid, w);
            out_min = mn;
            if (mn.get_sign() >= 0) break;
        }
        if (!out) return {fid, bs};
        return *out;
    }
    /// map_q() in double-doubles: the piece holding the point provably strictly inside, and the
    /// face after holding its image provably strictly inside; nothing if the bounds cannot tell.
    std::optional<std::pair<uint64_t, DW>> map_dd(const uint64_t fid, const DW& bs, const bool forward) const
    {
        using B = dd::Bounded;
        const int src = forward ? 0 : 1;
        const auto it = index[src].find(fid);
        if (it == index[src].end()) return std::make_pair(fid, bs);
        const auto det3 = [](const std::array<std::array<B, 3>, 3>& c) {
            return c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1]) -
                   c[1][0] * (c[0][1] * c[2][2] - c[0][2] * c[2][1]) +
                   c[2][0] * (c[0][1] * c[1][2] - c[0][2] * c[1][1]);
        };
        std::optional<size_t> cell;
        std::array<B, 2> q;
        for (const auto& [c, p] : it->second) {
            const SurfaceMap::Face& piece = forward ? cells[c]->before[p] : cells[c]->after[p];
            const std::array<DW, 3>& S = sub_dd[src][c][p];
            const B D = det3(S);
            const int sd = D.sign();
            if (sd == 0) return std::nullopt;
            std::array<B, 3> lam;
            bool out = false, sure = true;
            for (int k = 0; k < 3 && !out; ++k) {
                std::array<std::array<B, 3>, 3> Sk = S;
                Sk[k] = bs;
                lam[k] = det3(Sk);
                const int sk = lam[k].sign();
                if (sk == -sd) out = true;
                if (sk != sd) sure = false;
            }
            if (out) continue;
            if (!sure) return std::nullopt;
            // homogeneous, as map_q(): the coordinates scaled to sum to one
            const B sum = lam[0] + lam[1] + lam[2];
            std::array<B, 3> l;
            for (int k = 0; k < 3; ++k) {
                if (!dd::divide(lam[k], sum, l[k])) return std::nullopt;
            }
            q = {{B(0.), B(0.)}};
            for (int k = 0; k < 3; ++k) {
                for (int d = 0; d < 2; ++d) q[d] = q[d] + l[k] * B(piece.uv[k][d]);
            }
            cell = c;
            break;
        }
        if (!cell) return std::nullopt;
        const int dst_side = 1 - src;
        const auto& dst = forward ? cells[*cell]->after : cells[*cell]->before;
        for (size_t gi = 0; gi < dst.size(); ++gi) {
            const SurfaceMap::Face& g = dst[gi];
            const B ax(g.uv[0][0]), ay(g.uv[0][1]);
            const B e1x = B(g.uv[1][0]) - ax, e1y = B(g.uv[1][1]) - ay;
            const B e2x = B(g.uv[2][0]) - ax, e2y = B(g.uv[2][1]) - ay;
            const B D = e1x * e2y - e1y * e2x;
            const int sd = D.sign();
            if (sd == 0) return std::nullopt;
            const B rx = q[0] - ax, ry = q[1] - ay;
            const B n1 = rx * e2y - ry * e2x, n2 = e1x * ry - e1y * rx;
            const B n0 = D - n1 - n2;
            const std::array<int, 3> sg = {{n0.sign(), n1.sign(), n2.sign()}};
            if (sg[0] == -sd || sg[1] == -sd || sg[2] == -sd) continue;
            if (sg[0] != sd || sg[1] != sd || sg[2] != sd) return std::nullopt;
            std::array<B, 3> l;
            if (!dd::divide(n0, D, l[0]) || !dd::divide(n1, D, l[1]) || !dd::divide(n2, D, l[2])) {
                return std::nullopt;
            }
            std::array<B, 3> w = {{B(0.), B(0.), B(0.)}};
            for (int k = 0; k < 3; ++k) {
                const DW& gk = sub_dd[dst_side][*cell][gi][k];
                for (int d = 0; d < 3; ++d) w[d] = w[d] + l[k] * gk[d];
            }
            const B sum = w[0] + w[1] + w[2];
            for (auto& x : w) {
                if (!dd::divide(x, sum, x)) return std::nullopt;
            }
            return std::make_pair(g.fid, w);
        }
        return std::nullopt;
    }
};

/// Builds one operation's map.
class Builder
{
public:
    Builder(
        const history::VolumeEdit& e,
        const VolumeMap::Faces& faces,
        std::vector<const SurfaceMap::Cell*> cells,
        VolumeMapStats& stats,
        const VolumeMapOptions::Atlas use_atlas = VolumeMapOptions::Atlas::never)
        : m_use_atlas(use_atlas)
        , m_e(e)
        , m_faces(faces)
        , m_cells(std::move(cells))
        , m_stats(stats)
        , m_n(Vid(e.positions.size()))
    {
        m_K = e.tets;
        std::vector<uint32_t> ra;
        m_A = e.tets_after(&ra);
        for (size_t k = 0; k < m_K.size(); ++k) m_region[sorted(m_K[k])] = e.regions[k];
        for (size_t k = 0; k < m_A.size(); ++k) m_region[sorted(m_A[k])] = ra[k];
        for (const auto& t : faces.before) m_surf_b.insert(t.face);
        for (const auto& t : faces.after) m_surf_a.insert(t.face);
        m_cell_index = std::make_shared<CellIndex>(m_cells, &m_faces);
        m_Pb = e.positions;
        m_Pa = e.positions_after();
        if (e.has_exact()) {
            m_Xb = e.exact_positions();
            m_Xa = e.exact_positions_after();
            set_twin(m_Pb, m_Xb);
            set_twin(m_Pa, m_Xa);
        }
        for (const Tet& t : m_K) {
            const int o = m_Xb.empty()
                              ? orient(m_Pb[t[0]], m_Pb[t[1]], m_Pb[t[2]], m_Pb[t[3]])
                              : exact_det(m_Xb[t[0]], m_Xb[t[1]], m_Xb[t[2]], m_Xb[t[3]]).get_sign();
            if (o != 0) {
                m_sign = o;
                break;
            }
        }
    }

    std::unique_ptr<VolumeMap::OpMap> build()
    {
        m_op = std::make_unique<VolumeMap::OpMap>();
        try {
            switch (m_e.op) {
            case history::VolumeOp::collapse: build_collapse(); break;
            case history::VolumeOp::smooth: build_move(); break;
            default: build_swap(); break;
            }
        } catch (const Fail& f) {
            // Where the surface cannot be kept (the boundary of an open sheet, a weld), the volume
            // still can: one pair over the whole operation, every face of it kept.
            m_op = std::make_unique<VolumeMap::OpMap>();
            if (!volume_only()) throw;
            ++m_stats.surface_not_kept;
            m_op->keeps_surface = false;
            m_op->shared_bytes = m_cell_index->bytes();
            return std::move(m_op);
        }
        if (!keeps_surface()) {
            ++m_stats.surface_not_kept;
            m_op->keeps_surface = false;
        }
        m_op->shared_bytes = m_cell_index->bytes();
        return std::move(m_op);
    }

private:
    // ------------------------------------------------------------------ positions, regions
    /// P with room for vertex v.
    static void make_room(Positions& P, const Vid v)
    {
        if (P.size() <= v) P.resize(size_t(v) + 1, Eigen::Vector3d::Zero());
    }
    std::optional<uint32_t> region_of(const Tets& T) const
    {
        for (const Tet& t : T) {
            const auto it = m_region.find(sorted(t));
            if (it != m_region.end()) return it->second;
        }
        return std::nullopt;
    }

    // ------------------------------------------------------------------ embeddings
    /// A star-shaped embedding of T: its real geometry P if that is one, else a fallback.
    std::shared_ptr<StarPatch> embed(const Tets& T, const Positions& P, bool force, bool& real)
    {
        if (!force) {
            // the real geometry, exactly where the history holds exact positions, however thin
            // its kernel: the radial map then evaluates it exactly where doubles cannot
            if (auto S = StarPatch::make(T, P, twin(P))) {
                if (place_centre(*S)) {
                    real = true;
                    return std::make_shared<StarPatch>(std::move(*S));
                }
            }
        }
        real = false;
        if (auto S = spherical_patch(T, P)) return S;
        for (const auto& Q : {bowl(T, P), convex(T, P)}) {
            if (!Q) continue;
            if (auto S = StarPatch::make(T, *Q)) {
                if (place_centre(*S)) return std::make_shared<StarPatch>(std::move(*S));
            }
        }
        throw Fail("no star-shaped embedding");
    }
    std::shared_ptr<StarPatch> spherical_patch(const Tets& T, const Positions& P)
    {
        const auto Q = spherical(T, P);
        if (!Q) return nullptr;
        auto S = StarPatch::make(T, *Q);
        if (!S) return nullptr;
        if (!place_centre(*S)) return nullptr;
        return std::make_shared<StarPatch>(std::move(*S));
    }
    bool real_ok(const Tets& Tb, const Tets& Ta, const Positions& Pb, const Positions& Pa) const
    {
        for (const auto& [T, P] : {std::make_pair(&Tb, &Pb), std::make_pair(&Ta, &Pa)}) {
            auto S = StarPatch::make(*T, *P, twin(*P));
            if (!S || !place_centre(*S)) return false;
        }
        return true;
    }
    /// The exact twin of positions the builder made (the history's, a decomposition's states):
    /// the same layout, exactly; nothing for positions that are their own (all doubles). A twin
    /// is kept with the positions it was made for, and serves only positions equal to them.
    const QPositions* twin(const Positions& P) const
    {
        const auto it = m_twin.find(&P);
        if (it == m_twin.end()) return nullptr;
        const Positions& kept = it->second.first;
        if (kept.size() != P.size() ||
            (!P.empty() && std::memcmp(kept.data(), P.data(), P.size() * sizeof(P[0])) != 0)) {
            return nullptr;
        }
        return &it->second.second;
    }
    /// P's twin, or P exactly.
    QPositions twin_or_exact(const Positions& P) const
    {
        if (const auto* q = twin(P)) return *q;
        return to_q(P);
    }
    void set_twin(const Positions& P, QPositions q) { m_twin[&P] = {P, std::move(q)}; }
    /// Whether doubles may evaluate a pair of these patches (RadialPair::doubles).
    static bool doubles_ok(const StarPatch& a, const StarPatch& b)
    {
        const double kWell = std::ldexp(1., -20);
        for (const StarPatch* S : {&a, &b}) {
            if (S->off_doubles() || !S->centre_is_double()) return false;
            if (!(S->conditioning() >= kWell)) return false;
        }
        return true;
    }
    void add(
        const std::string& kind,
        const Tets& Tb,
        const Tets& Ta,
        const Faces& fixed,
        const Positions& Pb,
        const Positions& Pa,
        CapFn cap,
        const bool force = false)
    {
        auto p = std::make_unique<RadialPair>();
        p->kind = kind;
        p->fixed = fixed;
        p->cap = std::move(cap);
        bool rb = false, ra = false;
        p->Sb = embed(Tb, Pb, force, rb);
        p->Sa = embed(Ta, Pa, force, ra);
        if (keys(Tb) == keys(Ta) && !(rb && ra)) {
            // One triangulation before and after (a move): one embedding serves both, a real
            // one if either side is star-shaped; outside the cap's cone a point then follows
            // its tet's affine map, whatever the embedding.
            if (!rb && ra) p->Sb = p->Sa;
            p->Sa = p->Sb;
            p->real = rb || ra;
        } else {
            if (rb && ra) {
                // a common centre makes the map the identity on the cone over the fixed faces:
                // there the map keeps volume, however thin a tet
                std::vector<Vid> ov(m_e.op_vertices.begin(), m_e.op_vertices.end());
                if (!common_centre(*p->Sb, *p->Sa, ov)) ++m_stats.two_centres;
            }
            p->real = rb && ra;
        }
        p->doubles = doubles_ok(*p->Sb, *p->Sa);
        if (!p->doubles) ++m_stats.exact_pairs;
        ++(p->real ? m_stats.real_pairs : m_stats.fallback_pairs);
        m_op->pairs.push_back(std::move(p));
    }

    // ------------------------------------------------------------------ cap maps
    /// The surface map's local map on the cap, the faces given in the pairs' naming, which
    /// `to_real_*` / `from_real_*` translate to and from the operation's faces.
    CapFn cell_cap(
        Rename to_real_b = nullptr,
        Rename from_real_b = nullptr,
        Rename to_real_a = nullptr,
        Rename from_real_a = nullptr) const
    {
        const auto cells = m_cell_index;
        const VolumeMap::Faces* F = &m_faces;
        const bool barycentric = m_cells.empty() && m_e.op == history::VolumeOp::smooth;
        CapFn out = [=](const Tri& face, const Eigen::Vector3d& w, const bool forward) -> FacePoint {
            if (barycentric) return {face, w}; // a move the surface map keeps barycentric
            const Rename& to_r = forward ? to_real_b : to_real_a;
            const Rename& from_r = forward ? from_real_a : from_real_b;
            const auto& src = forward ? F->before : F->after;
            const auto& dst = forward ? F->after : F->before;
            const auto [g, wg] = to_r ? to_r(face, w) : FacePoint{face, w};
            const auto* it = VolumeMap::Faces::find(src, g);
            if (!it) throw Fail("cap point on a face that is not tracked");
            Eigen::Vector3d bs;
            for (int k = 0; k < 3; ++k) bs[k] = wg[index_in(g, it->stored[k])];
            const auto [fid2, b2] = cells->map(it->fid, bs, forward);
            const auto* jt = VolumeMap::Faces::by_fid(dst, fid2);
            if (!jt) throw Fail("cap point mapped onto a face not among the tets");
            const Tri g2 = jt->face;
            const Tri& stored2 = jt->stored;
            Eigen::Vector3d w2;
            for (int k = 0; k < 3; ++k) w2[index_in(g2, stored2[k])] = b2[k];
            return from_r ? from_r(g2, w2) : FacePoint{g2, w2};
        };
        // the same exactly: the cells' layouts (doubles) taken as exact, so the cap map is one
        // piecewise linear map both ways
        const auto rename_q = [](const Rename& r, const Tri& f, const QW& w) -> QFacePoint {
            if (!r) return {f, w};
            if (r.q) return r.q(f, w);
            const auto [g, wd] = r(f, Eigen::Vector3d(w[0].to_double(), w[1].to_double(), w[2].to_double()));
            return {g, QW{{Rat(wd[0]), Rat(wd[1]), Rat(wd[2])}}};
        };
        out.q = [=](const Tri& face, const QW& w, const bool forward) -> QFacePoint {
            if (barycentric) return {face, w};
            const Rename& to_r = forward ? to_real_b : to_real_a;
            const Rename& from_r = forward ? from_real_a : from_real_b;
            const auto& src = forward ? F->before : F->after;
            const auto& dst = forward ? F->after : F->before;
            const auto [g, wg] = rename_q(to_r, face, w);
            const auto* it = VolumeMap::Faces::find(src, g);
            if (!it) throw Fail("cap point on a face that is not tracked");
            QW bs;
            for (int k = 0; k < 3; ++k) bs[k] = wg[index_in(g, it->stored[k])];
            const auto [fid2, b2] = cells->map_q(it->fid, bs, forward);
            const auto* jt = VolumeMap::Faces::by_fid(dst, fid2);
            if (!jt) throw Fail("cap point mapped onto a face not among the tets");
            const Tri g2 = jt->face;
            const Tri& stored2 = jt->stored;
            QW w2;
            for (int k = 0; k < 3; ++k) w2[index_in(g2, stored2[k])] = b2[k];
            return rename_q(from_r, g2, w2);
        };
        out.dd = [=](const Tri& face, const DW& w, const bool forward) -> std::optional<DFacePoint> {
            if (barycentric) return DFacePoint{face, w};
            const Rename& to_r = forward ? to_real_b : to_real_a;
            const Rename& from_r = forward ? from_real_a : from_real_b;
            Tri g = face;
            DW wg = w;
            if (to_r) {
                if (!to_r.dd) return std::nullopt;
                const auto tr = to_r.dd(face, w);
                if (!tr) return std::nullopt;
                g = tr->first;
                wg = tr->second;
            }
            const auto& src = forward ? F->before : F->after;
            const auto& dst = forward ? F->after : F->before;
            const auto* it = VolumeMap::Faces::find(src, g);
            if (!it) return std::nullopt;
            DW bs;
            for (int k = 0; k < 3; ++k) bs[k] = wg[index_in(g, it->stored[k])];
            const auto r = cells->map_dd(it->fid, bs, forward);
            if (!r) return std::nullopt;
            const auto* jt = VolumeMap::Faces::by_fid(dst, r->first);
            if (!jt) return std::nullopt;
            const Tri g2 = jt->face;
            DW w2;
            for (int k = 0; k < 3; ++k) w2[index_in(g2, jt->stored[k])] = r->second[k];
            if (from_r) {
                if (!from_r.dd) return std::nullopt;
                return from_r.dd(g2, w2);
            }
            return DFacePoint{g2, w2};
        };
        // The cells on which out.q is affine, in the face's coordinates: the pieces of the face
        // the surface map's cells hold, each cut by the faces after it maps onto, and by the
        // corner choices of a split face's renaming after.
        out.cells = [=](const Tri& face, const bool forward) -> std::vector<std::vector<QW>> {
            using Q = Rat;
            using Poly = std::vector<QW>;
            const QW e0{{Q(1.), Q(0.), Q(0.)}}, e1{{Q(0.), Q(1.), Q(0.)}}, e2{{Q(0.), Q(0.), Q(1.)}};
            const std::vector<Poly> whole = {{e0, e1, e2}};
            if (barycentric) return whole;
            const Rename& to_r = forward ? to_real_b : to_real_a;
            const Rename& from_r = forward ? from_real_a : from_real_b;
            const auto& src = forward ? F->before : F->after;
            const auto& dst = forward ? F->after : F->before;
            const Tri g = rename_q(to_r, face, e0).first;
            const auto* it = VolumeMap::Faces::find(src, g);
            if (!it) throw Fail("cap cells: a face that is not tracked");
            const auto idx = cells->index[forward ? 0 : 1].find(it->fid);
            if (idx == cells->index[forward ? 0 : 1].end()) return whole;
            // the face's point w in the stored order of its real face
            const auto bs_of = [&](const QW& w) {
                const auto [gg, wg] = rename_q(to_r, face, w);
                QW bs;
                for (int k = 0; k < 3; ++k) bs[k] = wg[index_in(g, it->stored[k])];
                return bs;
            };
            // 2D clipping by an affine function's sign, by its values at the vertices
            const auto clip = [](const Poly& p, const std::function<Q(const QW&)>& f) -> Poly {
                if (p.empty()) return p;
                std::vector<Q> val;
                bool pos = false, neg = false;
                for (const QW& w : p) {
                    val.push_back(f(w));
                    pos = pos || val.back().get_sign() > 0;
                    neg = neg || val.back().get_sign() < 0;
                }
                if (!neg) return pos ? p : Poly{};
                if (!pos) return {};
                Poly o;
                for (size_t i = 0; i < p.size(); ++i) {
                    const size_t j = (i + 1) % p.size();
                    const int si = val[i].get_sign(), sj = val[j].get_sign();
                    if (si >= 0) o.push_back(p[i]);
                    if ((si > 0 && sj < 0) || (si < 0 && sj > 0)) {
                        const Q tau = val[i] / (val[i] - val[j]);
                        QW w;
                        for (int c = 0; c < 3; ++c) w[c] = p[i][c] + tau * (p[j][c] - p[i][c]);
                        o.push_back(w);
                    }
                }
                return o.size() < 3 ? Poly{} : o;
            };
            const auto det3 = [](const std::array<QW, 3>& c) {
                return c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1]) -
                       c[1][0] * (c[0][1] * c[2][2] - c[0][2] * c[2][1]) +
                       c[2][0] * (c[0][1] * c[1][2] - c[0][2] * c[1][1]);
            };
            const int src_side = forward ? 0 : 1;
            const int dst_side = 1 - src_side;
            std::vector<Poly> result;
            for (const auto& [c, pi] : idx->second) {
                const SurfaceMap::Face& piece =
                    forward ? cells->cells[c]->before[pi] : cells->cells[c]->after[pi];
                const std::array<QW, 3>& S = cells->sub_q[src_side][c][pi];
                const Q D = det3(S);
                if (D.get_sign() == 0) continue;
                // the piece's coordinates of w, affine in w
                const auto lam = [&](const QW& w) {
                    const QW bs = bs_of(w);
                    std::array<Q, 3> l;
                    for (int k = 0; k < 3; ++k) {
                        std::array<QW, 3> Sk = S;
                        Sk[k] = bs;
                        l[k] = det3(Sk) / D;
                    }
                    return l;
                };
                Poly poly = whole[0];
                for (int k = 0; k < 3 && !poly.empty(); ++k) {
                    poly = clip(poly, [&](const QW& w) { return lam(w)[k]; });
                }
                if (poly.empty()) continue;
                const auto uv = [&](const QW& w) {
                    const auto l = lam(w);
                    std::array<Q, 2> q = {{Q(0.), Q(0.)}};
                    for (int k = 0; k < 3; ++k) {
                        for (int d = 0; d < 2; ++d) q[d] = q[d] + l[k] * Q(piece.uv[k][d]);
                    }
                    return q;
                };
                const auto& after = forward ? cells->cells[c]->after : cells->cells[c]->before;
                for (size_t gi = 0; gi < after.size(); ++gi) {
                    const SurfaceMap::Face& gf = after[gi];
                    const Q ax(gf.uv[0][0]), ay(gf.uv[0][1]);
                    const Q e1x = Q(gf.uv[1][0]) - ax, e1y = Q(gf.uv[1][1]) - ay;
                    const Q e2x = Q(gf.uv[2][0]) - ax, e2y = Q(gf.uv[2][1]) - ay;
                    const Q DD = e1x * e2y - e1y * e2x;
                    if (DD.get_sign() == 0) continue;
                    const auto l_of = [&](const QW& w) {
                        const auto q = uv(w);
                        const Q rx = q[0] - ax, ry = q[1] - ay;
                        const Q l1 = (rx * e2y - ry * e2x) / DD, l2 = (e1x * ry - e1y * rx) / DD;
                        return std::array<Q, 3>{{Q(1.) - l1 - l2, l1, l2}};
                    };
                    Poly q = poly;
                    for (int k = 0; k < 3 && !q.empty(); ++k) {
                        q = clip(q, [&](const QW& w) { return l_of(w)[k]; });
                    }
                    if (q.empty()) continue;
                    const auto* jt = VolumeMap::Faces::by_fid(dst, gf.fid);
                    const std::vector<int> choose =
                        jt && from_r.chooses ? from_r.chooses(jt->face) : std::vector<int>{};
                    if (choose.empty()) {
                        result.push_back(std::move(q));
                        continue;
                    }
                    // the face after's coordinates (its naming), affine on this cell
                    const std::array<QW, 3>& G = cells->sub_q[dst_side][c][gi];
                    const auto w2_of = [&](const QW& w) {
                        const auto l = l_of(w);
                        QW st = {{Q(0.), Q(0.), Q(0.)}};
                        for (int j = 0; j < 3; ++j) {
                            for (int k = 0; k < 3; ++k) st[k] = st[k] + l[j] * G[j][k];
                        }
                        QW w2;
                        for (int k = 0; k < 3; ++k) w2[index_in(jt->face, jt->stored[k])] = st[k];
                        return w2;
                    };
                    for (size_t a = 0; a < choose.size(); ++a) {
                        Poly r = q;
                        for (size_t b = 0; b < choose.size() && !r.empty(); ++b) {
                            if (b == a) continue;
                            r = clip(r, [&](const QW& w) {
                                const QW w2 = w2_of(w);
                                return w2[choose[b]] - w2[choose[a]];
                            });
                        }
                        if (!r.empty()) result.push_back(std::move(r));
                    }
                }
            }
            return result;
        };
        return out;
    }
    static CapFn no_cap()
    {
        return [](const Tri&, const Eigen::Vector3d&, bool) -> FacePoint {
            throw Fail("cap point on a pair with no cap");
        };
    }
    /// The tracked faces the surface map's cells hold, before and after.
    Faces cap_faces(const bool after) const
    {
        const std::set<uint64_t> fids = m_cell_index->fids(after ? 1 : 0);
        Faces out;
        for (const auto& tr : after ? m_faces.after : m_faces.before) {
            if (fids.count(tr.fid)) out.insert(tr.face);
        }
        return out;
    }

    // ------------------------------------------------------------------ virtual vertices
    /// Places each of `W` in `tets` (the decomposition's tets after its collapse) where its tets
    /// are as far from flat as an LP can make them, starting where it is.
    void lp_place(const std::vector<Vid>& W, const Tets& tets, Positions& pos) const
    {
        for (int sweep = 0; sweep < 2; ++sweep) {
            for (const Vid w : W) {
                const Tets ts = with_vertex(tets, w);
                if (ts.empty()) continue;
                std::vector<Eigen::Vector3d> N;
                std::vector<double> b;
                double ell = 0;
                for (const Tet& t : ts) {
                    const auto det_at = [&](const Eigen::Vector3d& x) {
                        Eigen::Vector3d q[4];
                        for (int k = 0; k < 4; ++k) q[k] = t[k] == w ? x : pos[t[k]];
                        return m_sign * (q[1] - q[0]).dot((q[2] - q[0]).cross(q[3] - q[0]));
                    };
                    const double h = det_at(Eigen::Vector3d::Zero());
                    Eigen::Vector3d g;
                    for (int k = 0; k < 3; ++k) g[k] = det_at(Eigen::Vector3d::Unit(k)) - h;
                    const double l = g.norm() + 1e-300;
                    N.push_back(-g / l);
                    b.push_back(h / l);
                    for (const Vid v : t) {
                        if (v != w) ell = std::max(ell, (pos[v] - pos[w]).norm());
                    }
                }
                const auto r = chebyshev(N, b, pos[w], ell, ell);
                if (r && r->second > 0) pos[w] = r->first;
            }
        }
    }
    /// Positions for a decomposition's states: every virtual vertex at its chord's midpoint
    /// once split (an exact subdivision: exactly, in their twins), then where lp_place() puts
    /// it after the collapse.
    void virtual_states(
        const Decomposition& d,
        const Positions& pos,
        const Vid j,
        Positions& p1,
        Positions& p2)
    {
        QPositions q1 = twin_or_exact(pos);
        p1 = pos;
        std::vector<Vid> W;
        const wmtk::Rational half(0.5);
        for (const auto& [w, x] : d.virtuals) {
            make_room(p1, w);
            if (q1.size() <= w) q1.resize(size_t(w) + 1, to_q(Eigen::Vector3d::Zero()));
            for (int c = 0; c < 3; ++c) q1[w][c] = (q1[j][c] + q1[x][c]) * half;
            p1[w] = to_d(q1[w]);
            W.push_back(w);
        }
        p2 = p1;
        if (!W.empty()) lp_place(W, d.collapsed, p2);
        QPositions q2 = q1;
        for (const Vid w : W) q2[w] = to_q(p2[w]);
        set_twin(p1, std::move(q1));
        set_twin(p2, std::move(q2));
    }
    /// The positions of a decomposition step, before and after.
    std::pair<const Positions*, const Positions*> state_positions(
        const std::string& kind,
        const Positions& real_b,
        const Positions& real_a,
        const Positions& p1,
        const Positions& p2) const
    {
        if (kind == "split") return {&p1, &p1};
        if (kind.rfind("refined", 0) == 0) return {&p1, &p2};
        if (kind == "unsplit") return {&p2, &p2};
        return {&real_b, &real_a};
    }
    /// Every region, to add_decomposition().
    static constexpr uint32_t kAll = uint32_t(-1);
    /// Adds a decomposition's pairs of region r (the first time each), regions followed through
    /// the steps; r = kAll: all of them.
    void add_decomposition(
        const Decomposition& d,
        const uint32_t r,
        std::vector<char>& added,
        const Positions& real_b,
        const Positions& real_a,
        const Positions& p1,
        const Positions& p2,
        const CapFn& cap,
        const std::string& prefix = "")
    {
        std::map<Tet, uint32_t> region = m_region;
        for (size_t k = 0; k < d.pairs.size(); ++k) {
            const PairSpec& p = d.pairs[k];
            std::optional<uint32_t> rp;
            for (const Tet& t : p.before) {
                const auto it = region.find(sorted(t));
                if (it != region.end()) {
                    rp = it->second;
                    break;
                }
            }
            if (!rp && r != kAll) throw Fail("decomposition: a step in no known region");
            if (rp) {
                for (const Tet& t : p.after) region.emplace(sorted(t), *rp);
            }
            if ((r != kAll && *rp != r) || added[k]) continue;
            added[k] = 1;
            const auto [Pb, Pa] = state_positions(p.kind, real_b, real_a, p1, p2);
            const bool has_cap = !p.cap_before.empty() || !p.cap_after.empty();
            add(prefix + p.kind, p.before, p.after, p.fixed, *Pb, *Pa, has_cap ? cap : no_cap());
        }
    }

    /// Drops the pairs added so far: the operation goes through a decomposition as a whole.
    void drop_pairs()
    {
        for (const auto& p : m_op->pairs) {
            if (dynamic_cast<const RadialPair*>(p.get())) {
                --(p->real ? m_stats.real_pairs : m_stats.fallback_pairs);
                if (!static_cast<const RadialPair*>(p.get())->doubles) --m_stats.exact_pairs;
            }
        }
        m_op->pairs.clear();
    }
    /// Whether every tracked face the surface map's cells map before the operation is on the
    /// boundary of a patch a pair maps (it, or a piece of it a split made): else the map does not
    /// keep the surface there.
    bool keeps_surface() const
    {
        for (const Tri& f : cap_faces(false)) {
            bool found = false;
            for (const auto& p : m_op->pairs) {
                if (const auto* ap = dynamic_cast<const AtlasPair*>(p.get())) {
                    found = found || ap->boundary_before.count(f) > 0;
                    continue;
                }
                const auto* rp = dynamic_cast<const RadialPair*>(p.get());
                if (!rp) continue;
                for (const Tri& g : rp->Sb->faces()) {
                    int common = 0, virtual_corners = 0;
                    for (const Vid v : g) {
                        common += contains(f, v);
                        virtual_corners += v >= m_n;
                    }
                    found = found || common == 3 || (common == 2 && virtual_corners == 1);
                }
            }
            if (!found) return false;
        }
        return true;
    }
    /// One pair over all the tets the operation changes, every face of the patch kept: a
    /// bijection of the volume that leaves the tracked surface to the radial map. The removed
    /// vertex's whole star for a collapse (its boundary, the link, stays), the swap's tets, the
    /// moved vertex's star.
    bool volume_only()
    {
        Tets B, A;
        if (m_e.op == history::VolumeOp::collapse) {
            const Vid i = m_e.op_vertices[0], j = m_e.op_vertices[1];
            B = with_vertex(m_K, i);
            const auto c = collapse(B, i, j);
            if (!c) return false;
            A = *c;
        } else if (m_e.op == history::VolumeOp::smooth) {
            B = A = with_vertex(m_K, m_e.op_vertices[0]);
        } else {
            const std::set<Tet> kb = keys(m_K), ka = keys(m_A);
            for (const Tet& t : m_K) {
                if (!ka.count(sorted(t))) B.push_back(t);
            }
            for (const Tet& t : m_A) {
                if (!kb.count(sorted(t))) A.push_back(t);
            }
        }
        const auto p = make_pair("volume only", B, A, {}, {});
        if (!p) return false;
        try {
            add("volume only", B, A, p->fixed, m_Pb, m_Pa, no_cap());
        } catch (const Fail&) {
            return false;
        }
        return true;
    }

    // ------------------------------------------------------------------ collapse
    /// Whether the surface map's cells holding a face of side M's cap in the collapse of i into
    /// j -- M's tracked faces at i before, at j after -- hold no other face: the cap is whole
    /// cells, so M's small pair maps it whatever patch the surface map took.
    bool cells_within(const Tets& M, const Vid i, const Vid j) const
    {
        Tets Ma = M;
        for (Tet& t : Ma) std::replace(t.begin(), t.end(), i, j);
        const auto Bb = boundary(M), Ba = boundary(Ma);
        if (!Bb || !Ba) return false;
        const volume::Faces cap_b = minus(*Bb, *Ba), cap_a = minus(*Ba, *Bb);
        std::set<uint64_t> fb, fa;
        for (const auto& t : m_faces.before) {
            if (cap_b.count(t.face)) fb.insert(t.fid);
        }
        for (const auto& t : m_faces.after) {
            if (cap_a.count(t.face)) fa.insert(t.fid);
        }
        if (fb.size() != cap_b.size() || fa.size() != cap_a.size()) return false;
        bool any = false;
        for (const auto* c : m_cells) {
            const bool touches =
                std::any_of(c->before.begin(), c->before.end(), [&](const auto& f) {
                    return fb.count(f.fid) > 0;
                });
            if (!touches) continue;
            any = true;
            for (const auto& f : c->before) {
                if (!fb.count(f.fid)) return false;
            }
            for (const auto& f : c->after) {
                if (!fa.count(f.fid)) return false;
            }
        }
        return any;
    }

    /// Side M of the collapse of i into j through the exact atlas, f_k laid out as the surface
    /// map's one cell over M's umbrella lays it out; nothing (counted) if that cannot be: the
    /// umbrella not all tracked or not one cell's faces, a cell with split faces, a chord at j
    /// (its virtual vertex would move faces of M's boundary), a tet flat at the history's
    /// positions, no lift.
    std::unique_ptr<AtlasPair> atlas_pair(const Tets& M, const Vid i, const Vid j)
    {
        const auto refuse = [&](const std::string& why) {
            ++m_stats.atlas_refused;
            ++m_stats.atlas_refusals[why];
            return std::unique_ptr<AtlasPair>();
        };
        const auto Ma = collapse(M, i, j);
        if (!Ma || Ma->empty()) return refuse("no tets after");
        const auto Bb = boundary(M), Ba = boundary(*Ma);
        if (!Bb || !Ba) return refuse("not a manifold side");
        std::set<uint64_t> fids;
        for (const Tri& f : *Bb) {
            if (!contains(f, i)) continue;
            const auto* tr = VolumeMap::Faces::find(m_faces.before, f);
            if (!tr) return refuse("an umbrella face not tracked");
            fids.insert(tr->fid);
        }
        const SurfaceMap::Cell* cell = nullptr;
        for (const auto* c : m_cells) {
            for (const auto& f : c->before) {
                if (!fids.count(f.fid)) continue;
                if (cell && cell != c) return refuse("the umbrella in several cells");
                cell = c;
            }
        }
        if (!cell || cell->before.size() != fids.size()) return refuse("the cell is not the umbrella");
        std::map<Vid, std::array<double, 2>> cap;
        const auto put = [&](const std::vector<VolumeMap::Faces::Tracked>& side,
                             const SurfaceMap::Face& f) -> const VolumeMap::Faces::Tracked* {
            for (int k = 0; k < 3; ++k) {
                if (f.sub[k] != Eigen::Vector3d::Unit(k)) return nullptr;
            }
            const auto* tr = VolumeMap::Faces::by_fid(side, f.fid);
            if (!tr) return nullptr;
            for (int k = 0; k < 3; ++k) {
                const std::array<double, 2> p = {{f.uv[k].x(), f.uv[k].y()}};
                const auto [it, fresh] = cap.emplace(tr->stored[k], p);
                if (!fresh && it->second != p) return nullptr;
            }
            return tr;
        };
        for (const auto& f : cell->before) {
            if (!put(m_faces.before, f)) return refuse("the cell's layout (split faces or two points)");
        }
        // the cell's faces after: the fan of j over the same corners, M's new faces at j
        volume::Faces fan, cell_after;
        for (const Tri& f : *Ba) {
            if (contains(f, j) && !Bb->count(f)) fan.insert(f);
        }
        for (const auto& f : cell->after) {
            const auto* tr = put(m_faces.after, f);
            if (!tr) return refuse("the cell's layout after");
            cell_after.insert(tr->face);
        }
        if (cell_after != fan) return refuse("the cell after is not the fan of j");
        // j stays, as do the others: one set of positions
        const bool exact = !m_Xb.empty();
        for (const Tet& t : *Ma) {
            for (const Vid v : t) {
                if (m_Pa.size() <= v || m_Pb.size() <= v || m_Pa[v] != m_Pb[v]) return refuse("a vertex moves");
                if (exact && !(m_Xa[v][0] == m_Xb[v][0] && m_Xa[v][1] == m_Xb[v][1] && m_Xa[v][2] == m_Xb[v][2])) {
                    return refuse("a vertex moves");
                }
            }
        }
        atlas::CollapseInput in;
        in.tets = M;
        in.X = m_Pb;
        if (exact) in.Xq = m_Xb;
        in.i = i;
        in.j = j;
        atlas::Options opt;
        opt.cap = std::move(cap);
        auto A = std::make_shared<const atlas::CollapseAtlas>(atlas::CollapseAtlas::build(in, opt));
        if (!A->ok()) return refuse("atlas: " + A->report().failure);
        if (!A->report().certified) return refuse("atlas: not certified");
        if (A->report().chords_at_j > 0) return refuse("a chord at j");
        auto p = std::make_unique<AtlasPair>();
        p->kind = "atlas";
        p->real = true;
        p->A = std::move(A);
        p->Tb = M;
        p->Ta = *Ma;
        for (size_t k = 0; k < M.size(); ++k) p->kb[sorted(M[k])] = k;
        for (size_t k = 0; k < Ma->size(); ++k) p->ka[sorted((*Ma)[k])] = k;
        p->P = m_Pb;
        if (exact) {
            p->Pq = m_Xb;
        } else {
            p->Pq.reserve(m_Pb.size());
            for (const auto& x : m_Pb) p->Pq.push_back({{atlas::Q(x[0]), atlas::Q(x[1]), atlas::Q(x[2])}});
        }
        p->boundary_before = *Bb;
        // the tracked faces: as the surface map's cell maps them
        {
            const CapFn cell_map = cell_cap();
            Eigen::Vector3d lo = m_Pb[M[0][0]], hi = lo;
            for (const Tet& t : M) {
                for (const Vid v : t) {
                    lo = lo.cwiseMin(m_Pb[v]);
                    hi = hi.cwiseMax(m_Pb[v]);
                }
            }
            const double size = (hi - lo).norm();
            const std::array<Eigen::Vector3d, 4> ws = {
                {Eigen::Vector3d(1, 1, 1) / 3, Eigen::Vector3d(0.6, 0.3, 0.1),
                 Eigen::Vector3d(0.1, 0.6, 0.3), Eigen::Vector3d(0.3, 0.1, 0.6)}};
            for (const Tri& f : *Bb) {
                if (!contains(f, i)) continue;
                const Tet* home = nullptr;
                for (const Tet& t : M) {
                    if (std::count_if(f.begin(), f.end(), [&](Vid v) { return contains(t, v); }) == 3) {
                        home = &t;
                        break;
                    }
                }
                if (!home) continue;
                for (const auto& w : ws) {
                    Tet t = *home;
                    Eigen::Vector4d b = Eigen::Vector4d::Zero();
                    for (int k = 0; k < 3; ++k) b[index_in(t, f[k])] = w[k];
                    Eigen::Vector3d want = Eigen::Vector3d::Zero();
                    try {
                        const auto [g, wg] = cell_map(f, w, true);
                        for (int k = 0; k < 3; ++k) want += wg[k] * m_Pb[g[k]];
                        p->map(t, b, true);
                    } catch (const Fail&) {
                        return refuse("a tracked face the atlas or the cell cannot map");
                    }
                    Eigen::Vector3d got = Eigen::Vector3d::Zero();
                    for (int k = 0; k < 4; ++k) got += b[k] * m_Pb[t[k]];
                    m_stats.atlas_cap_deviation =
                        std::max(m_stats.atlas_cap_deviation, (got - want).norm() / size);
                }
            }
        }
        ++m_stats.atlas_pairs;
        return p;
    }

    void build_collapse()
    {
        if (m_e.op_vertices.size() != 2) throw Fail("collapse: not two vertices");
        const Vid i = m_e.op_vertices[0], j = m_e.op_vertices[1];
        const auto direct = collapse(m_K, i, j);
        if (!direct || keys(*direct) != keys(m_A)) throw Fail("collapse: the tets do not match it");
        // A collapse that changes the tracked surface's topology -- two sheets welded, a curve
        // pinched -- has no bijection of the surface, so no map of the volume keeps it: build()
        // maps the volume alone. A pair built here regardless would squeeze the volume between
        // the welded sheets into what the tets around them leave.
        if (!surface_link_condition(m_surf_b, i, j)) {
            throw Fail("collapse: the tracked surface changes topology");
        }
        const volume::Faces sa = surf_after(m_surf_b, i, j);
        const volume::Faces capB = cap_faces(false), capA = cap_faces(true);
        const bool j_on = std::any_of(m_surf_b.begin(), m_surf_b.end(), [j](const Tri& f) {
            return contains(f, j);
        });
        if (!j_on) {
            build_collapse_off(i, j, sa, capB, capA);
            return;
        }
        volume::Faces U, F;
        for (const Tri& f : m_surf_b) {
            if (contains(f, i)) U.insert(f);
        }
        for (const Tri& f : sa) {
            if (!m_surf_b.count(f)) F.insert(f);
        }
        const bool star_cells = capB == U && capA == F;
        const Positions &Pb = m_Pb, &Pa = m_Pa;
        const CapFn cell = cell_cap();
        std::optional<Decomposition> dec;
        std::vector<char> added;
        Positions p1, p2;
        const std::vector<Tets> i_sides = sides(m_K, i, m_surf_b);
        const std::vector<Tets> j_sides = sides(m_K, j, m_surf_b);
        const std::vector<Tets> both_sides =
            star_cells ? std::vector<Tets>{} : side_groups(m_K, m_surf_b);
        // Each side in a region of its own, as between simwild's tags: a side the decomposition
        // maps takes its region's steps. Else (one region all round, as in tetwild) a side that
        // needs it sends the whole collapse through it.
        std::set<uint32_t> side_regions;
        for (const Tets& M : i_sides) {
            if (const auto r = region_of(M)) side_regions.insert(*r);
        }
        const bool distinct = side_regions.size() == i_sides.size();
        std::set<Tet> covered;
        for (const Tets& M : i_sides) {
            if (std::all_of(M.begin(), M.end(), [&](const Tet& t) {
                    return covered.count(sorted(t)) > 0;
                })) {
                continue;
            }
            const auto r = region_of(M);
            if (!r) throw Fail("collapse: a side in no region");
            const std::set<Tet> km = keys(M);
            std::vector<Tets> Ns;
            for (const Tets& N : j_sides) {
                const std::set<Tet> kn = keys(N);
                if (std::any_of(km.begin(), km.end(), [&](const Tet& t) { return kn.count(t); })) {
                    Ns.push_back(N);
                }
            }
            Tets MN = M;
            for (const Tets& N : Ns) MN = merged(MN, N);
            const Tets* full_group = nullptr;
            for (const Tets& G : both_sides) {
                const std::set<Tet> kg = keys(G);
                if (kg.count(sorted(M[0])) && kg.size() > keys(MN).size()) {
                    full_group = &G;
                    break;
                }
            }
            const char cls = side_class(M, i, j);
            const bool vanishing =
                cls == 'b' && !Ns.empty() && std::all_of(km.begin(), km.end(), [&](const Tet& t) {
                    return keys(Ns[0]).count(t) > 0;
                });
            struct Candidate
            {
                std::string kind;
                Tets before;
                bool real_only;
            };
            std::vector<Candidate> candidates;
            if (star_cells) {
                if (cls == 'a') candidates.push_back({"small", M, true});
                if (vanishing) candidates.push_back({"vanishing side", Ns[0], true});
            }
            if (!Ns.empty()) candidates.push_back({"single", MN, true});
            if (full_group) candidates.push_back({"single", *full_group, true});
            // the exact atlas over M: first, or once the radial maps on the real geometry fail
            if (m_use_atlas != VolumeMapOptions::Atlas::never && (cls == 'a' || cls == 'c')) {
                const Candidate a{"atlas", M, false};
                if (m_use_atlas == VolumeMapOptions::Atlas::first) {
                    candidates.insert(candidates.begin(), a);
                } else {
                    candidates.push_back(a);
                }
            }
            if (star_cells) {
                if (cls == 'a') candidates.push_back({"small", M, false});
                if (vanishing) candidates.push_back({"vanishing side", Ns[0], false});
            } else if (!Ns.empty()) {
                candidates.push_back({"single", MN, false});
                if (full_group) candidates.push_back({"single", *full_group, false});
            } else if (cls == 'a' && cells_within(M, i, j)) {
                // A side j does not reach, the surface map's cells over both stars (a vertex of
                // a curve collapsed into one of a sheet): its cap is i's faces on other sheets.
                candidates.push_back({"small", M, true});
                candidates.push_back({"small", M, false});
            }
            bool done = false;
            for (const Candidate& c : candidates) {
                if (std::any_of(c.before.begin(), c.before.end(), [&](const Tet& t) {
                        return covered.count(sorted(t)) > 0;
                    })) {
                    continue;
                }
                if (c.kind == "atlas") {
                    if (auto p = atlas_pair(M, i, j)) {
                        for (const Tet& t : M) covered.insert(sorted(t));
                        m_op->pairs.push_back(std::move(p));
                        done = true;
                        break;
                    }
                    continue;
                }
                std::optional<Tets> Na;
                if (c.kind == "vanishing side") {
                    Tets a;
                    for (const Tet& t : c.before) {
                        if (!contains(t, i)) a.push_back(t);
                    }
                    Na = a;
                } else {
                    Na = collapse(c.before, i, j);
                }
                if (!Na) continue;
                if (!make_pair(c.kind, c.before, *Na, m_surf_b, sa)) continue;
                const volume::Faces Bb = *boundary(c.before), Ba = *boundary(*Na);
                const volume::Faces cb = intersect(Bb, capB), ca = intersect(Ba, capA);
                if (minus(Bb, cb) != minus(Ba, ca)) continue;
                if (c.real_only && !real_ok(c.before, *Na, Pb, Pa)) continue;
                try {
                    add(c.kind, c.before, *Na, minus(Bb, cb), Pb, Pa, cell);
                } catch (const Fail&) {
                    continue;
                }
                for (const Tet& t : c.before) covered.insert(sorted(t));
                done = true;
                break;
            }
            if (done) continue;
            if (!star_cells) throw Fail("collapse: a side no pair over both stars maps");
            if (!dec) {
                std::string why;
                dec = decompose_collapse(m_K, i, j, m_surf_b, m_n, &why);
                if (!dec) throw Fail("collapse decomposition: " + why);
                virtual_states(*dec, Pb, j, p1, p2);
                added.assign(dec->pairs.size(), 0);
                ++m_stats.decompositions;
            }
            if (!distinct) {
                drop_pairs();
                add_decomposition(*dec, kAll, added, Pb, Pa, p1, p2, cell);
                return;
            }
            add_decomposition(*dec, *r, added, Pb, Pa, p1, p2, cell);
        }
        // When the surface map reparameterizes both i's and j's stars (!star_cells), any side N of
        // j's star that shares no tet with i's star still bounds tracked faces in capB == capA that
        // the surface map moves; map N -> N with those faces as its cap and the rest fixed so both
        // sides of every tracked face move continuously together.
        if (!star_cells) {
            for (const Tets& N : j_sides) {
                const bool any_cov = std::any_of(N.begin(), N.end(), [&](const Tet& t) {
                    return covered.count(sorted(t)) > 0;
                });
                if (any_cov) {
                    const bool all_cov = std::all_of(N.begin(), N.end(), [&](const Tet& t) {
                        return covered.count(sorted(t)) > 0;
                    });
                    if (!all_cov) throw Fail("collapse: a j-side only partly covered");
                    continue;
                }
                const auto Bn = boundary(N);
                if (!Bn) throw Fail("collapse: a j-side is not a manifold");
                const volume::Faces cb = intersect(*Bn, capB), ca = intersect(*Bn, capA);
                if (cb.empty() && ca.empty()) continue;
                if (cb != ca) throw Fail("collapse: a j-side without i changes its cap faces");
                add("j-side", N, N, minus(*Bn, cb), Pb, Pa, cell);
                for (const Tet& t : N) covered.insert(sorted(t));
            }
        }
    }

    void build_collapse_off(
        const Vid i,
        const Vid j,
        const volume::Faces& sa,
        const volume::Faces& capB,
        const volume::Faces& capA)
    {
        const Positions &Pb = m_Pb, &Pa = m_Pa;
        struct Built
        {
            Tets before, after;
            volume::Faces fixed;
        };
        std::vector<Built> built;
        for (const Tets& M : sides(m_K, i, m_surf_b)) {
            const std::set<Tet> km = keys(M);
            Tets Nb = M;
            for (const Tets& N : sides(m_K, j, m_surf_b)) {
                const std::set<Tet> kn = keys(N);
                if (std::any_of(km.begin(), km.end(), [&](const Tet& t) { return kn.count(t); })) {
                    Nb = merged(M, N);
                    break;
                }
            }
            const auto Na = collapse(Nb, i, j);
            bool ok = Na && make_pair("single", Nb, *Na, m_surf_b, sa);
            if (ok) {
                const volume::Faces Bb = *boundary(Nb), Ba = *boundary(*Na);
                const volume::Faces cb = intersect(Bb, capB), ca = intersect(Ba, capA);
                ok = minus(Bb, cb) == minus(Ba, ca) && real_ok(Nb, *Na, Pb, Pa);
                if (ok) built.push_back({Nb, *Na, minus(Bb, cb)});
            }
            if (!ok) {
                build_reverse(i, j);
                return;
            }
        }
        const CapFn cell = cell_cap();
        for (const Built& b : built) add("single", b.before, b.after, b.fixed, Pb, Pa, cell);
    }

    /// j off the tracked surface: as complexes, collapsing i into j is collapsing j into i with
    /// the survivor named j. So: an interior collapse of j into i in j's region (no tracked face
    /// changes), then a move of i to where j was (the surface map's cells).
    void build_reverse(const Vid i, const Vid j)
    {
        const Positions &Pb = m_Pb, &Pa = m_Pa;
        const Tets Tj = with_vertex(m_K, j);
        Tets Ta;
        for (Tet t : Tj) {
            if (contains(t, i)) continue;
            std::replace(t.begin(), t.end(), j, i);
            Ta.push_back(t);
        }
        const auto p = make_pair("interior j->i", Tj, Ta, m_surf_b, m_surf_b);
        if (!p) throw Fail("collapse (reverse): the interior collapse is not a pair");
        Positions mid = Pb;
        mid[i] = Pa[j];
        if (const auto* qb = twin(Pb)) {
            QPositions q = *qb;
            q[i] = twin_or_exact(Pa)[j];
            set_twin(mid, std::move(q));
        }
        add("interior j->i", Tj, Ta, p->fixed, Pb, mid, no_cap());
        const auto K2 = collapse(m_K, j, i);
        if (!K2) throw Fail("collapse (reverse): the collapse makes a tet twice");
        Positions after = Pa;
        after[i] = Pa[j];
        if (const auto* qa = twin(Pa)) {
            QPositions q = *qa;
            q[i] = (*qa)[j];
            set_twin(after, std::move(q));
        }
        m_op->rename[j] = i;
        const auto rename_to = [](const Vid from, const Vid to) {
            Rename r;
            r.d = [from, to](const Tri& f, const Eigen::Vector3d& w) -> FacePoint {
                Tri g = f;
                std::replace(g.begin(), g.end(), from, to);
                const Tri gs = sorted(g);
                Eigen::Vector3d ws;
                for (int k = 0; k < 3; ++k) ws[index_in(gs, g[k])] = w[k];
                return {gs, ws};
            };
            r.q = [from, to](const Tri& f, const QW& w) -> QFacePoint {
                Tri g = f;
                std::replace(g.begin(), g.end(), from, to);
                const Tri gs = sorted(g);
                QW ws;
                for (int k = 0; k < 3; ++k) ws[index_in(gs, g[k])] = w[k];
                return {gs, ws};
            };
            r.dd = [from, to](const Tri& f, const DW& w) -> std::optional<DFacePoint> {
                Tri g = f;
                std::replace(g.begin(), g.end(), from, to);
                const Tri gs = sorted(g);
                DW ws;
                for (int k = 0; k < 3; ++k) ws[index_in(gs, g[k])] = w[k];
                return DFacePoint{gs, ws};
            };
            return r;
        };
        const CapFn cap = cell_cap(nullptr, nullptr, rename_to(i, j), rename_to(j, i));
        for (const Tets& M : sides(*K2, i, m_surf_b)) {
            volume::Faces caps;
            const volume::Faces Bm = *boundary(M);
            for (const Tri& f : Bm) {
                if (contains(f, i) && m_surf_b.count(f)) caps.insert(f);
            }
            add("move i", M, M, minus(Bm, caps), mid, after, cap);
        }
    }

    // ------------------------------------------------------------------ smoothing
    void build_move()
    {
        if (m_e.op_vertices.empty()) throw Fail("move: no vertex");
        const Vid v = m_e.op_vertices[0];
        const CapFn cap = cell_cap();
        for (const Tets& M : sides(with_vertex(m_K, v), v, m_surf_b)) {
            volume::Faces caps;
            const volume::Faces Bm = *boundary(M);
            for (const Tri& f : Bm) {
                if (contains(f, v) && m_surf_b.count(f)) caps.insert(f);
            }
            if (caps.empty()) continue;
            add("move", M, M, minus(Bm, caps), m_Pb, m_Pa, cap);
        }
    }

    // ------------------------------------------------------------------ swaps
    /// Region by region: the region's tets the swap removes onto the ones it adds, one pair;
    /// else the swap as an exact split of the shared edge (face) at a point m, then m collapsed
    /// into the apex whose fan the swap makes -- the collapse decomposed as above, its cap map
    /// the cell after the split's inverse.
    void build_swap()
    {
        const std::set<Tet> kb = keys(m_K), ka = keys(m_A);
        Tets removed, added;
        for (const Tet& t : m_K) {
            if (!ka.count(sorted(t))) removed.push_back(t);
        }
        for (const Tet& t : m_A) {
            if (!kb.count(sorted(t))) added.push_back(t);
        }
        // The sides of the tracked surface the swap changes: its tets before (after) joined
        // across faces that are not tracked, each side before matched with the side after that
        // keeps the same untracked faces.
        const std::vector<Tets> before_sides = side_groups(removed, m_surf_b);
        const std::vector<Tets> after_sides = side_groups(added, m_surf_a);
        std::vector<std::pair<Tets, Tets>> sides;
        bool matched = before_sides.size() == after_sides.size();
        for (const Tets& gb : before_sides) {
            const auto Bb = boundary(gb);
            bool found = false;
            for (const Tets& ga : after_sides) {
                const auto Ba = boundary(ga);
                if (Bb && Ba && minus(*Bb, m_surf_b) == minus(*Ba, m_surf_a)) {
                    sides.emplace_back(gb, ga);
                    found = true;
                    break;
                }
            }
            matched = matched && found;
        }
        std::set<uint32_t> side_regions;
        for (const auto& [gb, ga] : sides) side_regions.insert(m_region.at(sorted(gb[0])));
        const bool distinct = matched && side_regions.size() == sides.size();
        const Positions &Pb = m_Pb, &Pa = m_Pa;
        std::vector<size_t> undone;
        for (size_t k = 0; matched && k < sides.size(); ++k) {
            const auto& [Tb, Ta] = sides[k];
            if (const auto p = make_pair("swap side", Tb, Ta, m_surf_b, m_surf_a)) {
                if (real_ok(Tb, Ta, Pb, Pa)) {
                    try {
                        add("swap side", Tb, Ta, p->fixed, Pb, Pa, cell_cap());
                        continue;
                    } catch (const Fail&) {
                    }
                }
            }
            undone.push_back(k);
        }
        if (matched && undone.empty()) return;
        Decomposition dec;
        Positions pos, p1, p2;
        CapFn dec_cap;
        std::shared_ptr<SplitPair> split_all;
        swap_decomposition(removed, Pb, dec, pos, p1, p2, dec_cap, split_all);
        std::vector<char> dec_added(dec.pairs.size(), 0);
        ++m_stats.decompositions;
        if (!distinct) {
            // one region on both sides (tetwild), or sides that do not match: the whole swap
            drop_pairs();
            split_all->kind = "swap split";
            m_op->pairs.push_back(std::make_unique<SplitPair>(*split_all));
            add_decomposition(dec, kAll, dec_added, pos, Pa, p1, p2, dec_cap, "swap ");
            return;
        }
        for (const size_t k : undone) {
            const Tets& Tb = sides[k].first;
            const uint32_t r = m_region.at(sorted(Tb[0]));
            auto sp = std::make_unique<SplitPair>();
            sp->kind = "swap split";
            sp->common = split_all->common;
            sp->m = split_all->m;
            for (const Tet& t : Tb) {
                const Tet key = sorted(t);
                sp->removed[key] = split_all->removed.at(key);
                for (const auto& [sk, st] : split_all->split) {
                    std::set<Vid> a(st.begin(), st.end());
                    a.erase(sp->m);
                    std::set<Vid> b(t.begin(), t.end());
                    if (std::includes(b.begin(), b.end(), a.begin(), a.end())) sp->split[sk] = st;
                }
            }
            m_op->pairs.push_back(std::move(sp));
            add_decomposition(dec, r, dec_added, pos, Pa, p1, p2, dec_cap, "swap ");
        }
    }

    void swap_decomposition(
        const Tets& removed,
        const Positions& Pb,
        Decomposition& dec,
        Positions& pos,
        Positions& p1,
        Positions& p2,
        CapFn& cap,
        std::shared_ptr<SplitPair>& split_all)
    {
        std::set<Vid> common(removed[0].begin(), removed[0].end());
        for (const Tet& t : removed) {
            std::set<Vid> next;
            for (const Vid v : t) {
                if (common.count(v)) next.insert(v);
            }
            common = next;
        }
        if (common.size() != 2 && common.size() != 3) {
            throw Fail("swap: the removed tets do not share an edge or a face");
        }
        const Vid m = m_n;
        pos = Pb;
        make_room(pos, m);
        // the split point exactly at the centroid of the shared edge (face), in pos's twin
        {
            QPositions q = twin_or_exact(Pb);
            if (q.size() <= m) q.resize(size_t(m) + 1, to_q(Eigen::Vector3d::Zero()));
            const wmtk::Rational n(double(common.size()));
            for (int c = 0; c < 3; ++c) {
                wmtk::Rational sum(0.);
                for (const Vid v : common) sum = sum + q[v][c];
                q[m][c] = sum / n;
            }
            pos[m] = to_d(q[m]);
            set_twin(pos, std::move(q));
        }
        split_all = std::make_shared<SplitPair>();
        split_all->common.assign(common.begin(), common.end());
        split_all->m = m;
        Tets K1;
        const std::set<Tet> kr = keys(removed);
        for (const Tet& t : m_K) {
            if (!kr.count(sorted(t))) K1.push_back(t);
        }
        for (const Tet& t : removed) {
            split_all->removed[sorted(t)] = t;
            for (const Vid v : common) {
                Tet s = t;
                std::replace(s.begin(), s.end(), v, m);
                split_all->split[sorted(s)] = s;
                K1.push_back(s);
                m_region[sorted(s)] = m_region.at(sorted(t));
            }
        }
        volume::Faces surf1;
        std::map<Tri, Tri> sub_of;
        for (const Tri& f : m_surf_b) {
            const bool has_all =
                std::all_of(common.begin(), common.end(), [&](Vid v) { return contains(f, v); });
            if (!has_all) {
                surf1.insert(f);
                continue;
            }
            for (const Vid v : common) {
                Tri g = f;
                std::replace(g.begin(), g.end(), v, m);
                g = sorted(g);
                surf1.insert(g);
                sub_of[g] = f;
            }
        }
        const std::set<Tet> target = keys(m_A);
        std::set<Vid> ring;
        for (const Tet& t : removed) {
            for (const Vid v : t) {
                if (!common.count(v)) ring.insert(v);
            }
        }
        std::vector<Vid> order;
        for (const Vid c : ring) {
            const bool on = std::any_of(surf1.begin(), surf1.end(), [&](const Tri& f) {
                return contains(f, m) && contains(f, c);
            });
            if (on) order.push_back(c);
        }
        for (const Vid c : ring) {
            if (std::find(order.begin(), order.end(), c) == order.end()) order.push_back(c);
        }
        std::optional<Vid> apex;
        for (const Vid c : order) {
            const auto K2 = collapse(K1, m, c);
            if (K2 && keys(*K2) == target) {
                apex = c;
                break;
            }
        }
        if (!apex) throw Fail("swap: no split and collapse makes it");
        const Tets Kmc = merged(with_vertex(K1, m), with_vertex(K1, *apex));
        std::string why;
        auto d = decompose_collapse(Kmc, m, *apex, surf1, m + 1, &why);
        if (!d) throw Fail("swap decomposition: " + why);
        dec = std::move(*d);
        virtual_states(dec, pos, *apex, p1, p2);
        const std::vector<Vid> cv(common.begin(), common.end());
        // a piece of a split face (holding m) <-> the face it halves
        Rename to_real_b, from_real_b;
        to_real_b.d = [=](const Tri& f, const Eigen::Vector3d& w) -> FacePoint {
            if (!contains(f, m)) return {f, w};
            const Tri g = sub_of.at(f);
            Eigen::Vector3d out = Eigen::Vector3d::Zero();
            int n_in = 0;
            for (const Vid x : cv) n_in += contains(g, x);
            for (int k = 0; k < 3; ++k) {
                if (f[k] == m) {
                    for (const Vid u : cv) {
                        if (contains(g, u)) out[index_in(g, u)] += w[k] / n_in;
                    }
                } else {
                    out[index_in(g, f[k])] += w[k];
                }
            }
            return {g, out};
        };
        from_real_b.d = [=](const Tri& g, const Eigen::Vector3d& w) -> FacePoint {
            bool split = false;
            for (const auto& [piece, parent] : sub_of) split = split || parent == g;
            if (!split) return {g, w};
            std::map<Vid, double> lam;
            for (int k = 0; k < 3; ++k) lam[g[k]] = w[k];
            std::vector<Vid> cin;
            for (const Vid u : cv) {
                if (contains(g, u)) cin.push_back(u);
            }
            Vid lo = cin[0];
            for (const Vid u : cin) {
                if (lam[u] < lam[lo]) lo = u;
            }
            Tri f = g;
            std::replace(f.begin(), f.end(), lo, m);
            f = sorted(f);
            std::map<Vid, double> nb;
            for (const Vid v : g) {
                if (v == lo) continue;
                const bool in = std::find(cin.begin(), cin.end(), v) != cin.end();
                nb[v] = lam[v] - (in ? lam[lo] : 0);
            }
            nb[m] = double(cin.size()) * lam[lo];
            return {f, Eigen::Vector3d(nb[f[0]], nb[f[1]], nb[f[2]])};
        };
        // the same exactly: a split face's piece and the face it halves, coordinates moved
        // between them as rationals
        to_real_b.q = [=](const Tri& f, const QW& w) -> QFacePoint {
            if (!contains(f, m)) return {f, w};
            const Tri g = sub_of.at(f);
            QW out = {{Rat(0.), Rat(0.), Rat(0.)}};
            int n_in = 0;
            for (const Vid x : cv) n_in += contains(g, x);
            const Rat nq = Rat(double(n_in));
            for (int k = 0; k < 3; ++k) {
                if (f[k] == m) {
                    for (const Vid u : cv) {
                        if (contains(g, u)) out[index_in(g, u)] = out[index_in(g, u)] + w[k] / nq;
                    }
                } else {
                    out[index_in(g, f[k])] = out[index_in(g, f[k])] + w[k];
                }
            }
            return {g, out};
        };
        from_real_b.q = [=](const Tri& g, const QW& w) -> QFacePoint {
            bool split = false;
            for (const auto& [piece, parent] : sub_of) split = split || parent == g;
            if (!split) return {g, w};
            std::map<Vid, Rat> lam;
            for (int k = 0; k < 3; ++k) lam[g[k]] = w[k];
            std::vector<Vid> cin;
            for (const Vid u : cv) {
                if (contains(g, u)) cin.push_back(u);
            }
            Vid lo = cin[0];
            for (const Vid u : cin) {
                if (lam[u] < lam[lo]) lo = u;
            }
            Tri f = g;
            std::replace(f.begin(), f.end(), lo, m);
            f = sorted(f);
            std::map<Vid, Rat> nb;
            for (const Vid v : g) {
                if (v == lo) continue;
                const bool in = std::find(cin.begin(), cin.end(), v) != cin.end();
                nb[v] = in ? lam[v] - lam[lo] : lam[v];
            }
            nb[m] = Rat(double(cin.size())) * lam[lo];
            return {f, QW{{nb[f[0]], nb[f[1]], nb[f[2]]}}};
        };
        to_real_b.dd = [=](const Tri& f, const DW& w) -> std::optional<DFacePoint> {
            if (!contains(f, m)) return DFacePoint{f, w};
            const auto it = sub_of.find(f);
            if (it == sub_of.end()) return std::nullopt;
            const Tri g = it->second;
            DW out = {{dd::Bounded(0.), dd::Bounded(0.), dd::Bounded(0.)}};
            int n_in = 0;
            for (const Vid x : cv) n_in += contains(g, x);
            const dd::Bounded nd{double(n_in)};
            for (int k = 0; k < 3; ++k) {
                if (f[k] == m) {
                    dd::Bounded share;
                    if (!dd::divide(w[k], nd, share)) return std::nullopt;
                    for (const Vid u : cv) {
                        if (contains(g, u)) out[index_in(g, u)] = out[index_in(g, u)] + share;
                    }
                } else {
                    out[index_in(g, f[k])] = out[index_in(g, f[k])] + w[k];
                }
            }
            return DFacePoint{g, out};
        };
        from_real_b.dd = [=](const Tri& g, const DW& w) -> std::optional<DFacePoint> {
            bool split = false;
            for (const auto& [piece, parent] : sub_of) split = split || parent == g;
            if (!split) return DFacePoint{g, w};
            std::map<Vid, dd::Bounded> lam;
            for (int k = 0; k < 3; ++k) lam[g[k]] = w[k];
            std::vector<Vid> cin;
            for (const Vid u : cv) {
                if (contains(g, u)) cin.push_back(u);
            }
            Vid lo = cin[0];
            for (const Vid u : cin) {
                if (u == lo) continue;
                const int s = (lam[u] - lam[lo]).sign();
                if (s == 0) return std::nullopt;
                if (s < 0) lo = u;
            }
            Tri f = g;
            std::replace(f.begin(), f.end(), lo, m);
            f = sorted(f);
            std::map<Vid, dd::Bounded> nb;
            for (const Vid v : g) {
                if (v == lo) continue;
                const bool in = std::find(cin.begin(), cin.end(), v) != cin.end();
                nb[v] = in ? lam[v] - lam[lo] : lam[v];
            }
            nb[m] = dd::Bounded(double(cin.size())) * lam[lo];
            return DFacePoint{f, DW{{nb[f[0]], nb[f[1]], nb[f[2]]}}};
        };
        // from_real_b chooses, on a split face, the piece of the corner whose coordinate is
        // least, among those of the split simplex in the face, ties to the first in cv's order
        from_real_b.chooses = [=](const Tri& g) -> std::vector<int> {
            bool split = false;
            for (const auto& [piece, parent] : sub_of) split = split || parent == g;
            if (!split) return {};
            std::vector<int> out;
            for (const Vid u : cv) {
                if (contains(g, u)) out.push_back(index_in(g, u));
            }
            return out;
        };
        cap = cell_cap(to_real_b, from_real_b);
    }

    VolumeMapOptions::Atlas m_use_atlas;
    /// Exact twins of positions (twin()).
    std::map<const Positions*, std::pair<Positions, QPositions>> m_twin;
    const history::VolumeEdit& m_e;
    const VolumeMap::Faces& m_faces;
    std::vector<const SurfaceMap::Cell*> m_cells;
    std::shared_ptr<CellIndex> m_cell_index;
    VolumeMapStats& m_stats;
    Vid m_n;
    Tets m_K, m_A;
    std::map<Tet, uint32_t> m_region;
    volume::Faces m_surf_b, m_surf_a;
    Positions m_Pb, m_Pa;
    /// The exact positions, where the history holds exact ones; empty: m_Pb and m_Pa are.
    std::vector<history::ExactPoint> m_Xb, m_Xa;
    int m_sign = 1;
    std::unique_ptr<VolumeMap::OpMap> m_op;
};

/// Adds the counts of `from` to `to`.
void add(VolumeMapStats& to, const VolumeMapStats& from)
{
    to.built += from.built;
    to.failed += from.failed;
    for (const auto& [why, n] : from.failures) to.failures[why] += n;
    to.real_pairs += from.real_pairs;
    to.fallback_pairs += from.fallback_pairs;
    to.exact_pairs += from.exact_pairs;
    to.two_centres += from.two_centres;
    to.decompositions += from.decompositions;
    to.atlas_pairs += from.atlas_pairs;
    to.atlas_refused += from.atlas_refused;
    for (const auto& [why, n] : from.atlas_refusals) to.atlas_refusals[why] += n;
    to.atlas_cap_deviation = std::max(to.atlas_cap_deviation, from.atlas_cap_deviation);
    to.surface_not_kept += from.surface_not_kept;
    to.inverted_ops += from.inverted_ops;
    to.region_changed += from.region_changed;
    to.through_failed += from.through_failed;
    to.dd_steps += from.dd_steps;
    to.exact_steps += from.exact_steps;
    to.exact_locates += from.exact_locates;
}

/// The volume history's surface ids are the recorder's; the saved surface history may number
/// faces differently only before its first recorded edit, which the offset skips.
SurfaceMapOptions volume_options()
{
    SurfaceMapOptions o;
    o.collapse_patch = CollapsePatch::removed_star;
    return o;
}

} // namespace

struct VolumeMap::Shared
{
    std::mutex mutex;
    /// Per operation: 0 not built yet, 1 built, 2 failed.
    std::vector<char> built;
    /// The maps kept, the most recently used first, and the bytes they take.
    struct Kept
    {
        std::shared_ptr<const OpMap> map;
        size_t bytes;
        std::list<size_t>::iterator at;
    };
    std::unordered_map<size_t, Kept> kept;
    std::list<size_t> recent;
    size_t bytes = 0;
    VolumeMapStats stats;
};

VolumeMap::VolumeMap(
    const history::SurfaceHistory& surface,
    history::VolumeHistory volume,
    const VolumeMapOptions& options)
    : m_volume(std::move(volume))
    , m_options(options)
    , m_surface(surface, volume_options())
    , m_shared(std::make_unique<Shared>())
{
    // The volume history must be the one recorded with this surface history: its operations'
    // edits, their surface vertices, are this history's.
    if (m_volume.surface) {
        const history::SurfaceKey key = history::surface_key(surface);
        if (key.edits != m_volume.surface->edits) {
            log_and_throw_error(
                "volume map: the volume history was recorded with a surface history of {} "
                "edits, not with this one, of {}",
                m_volume.surface->edits,
                key.edits);
        }
        if (key.hash != m_volume.surface->hash) {
            log_and_throw_error(
                "volume map: the volume history was recorded with another surface history, of "
                "as many edits ({})",
                key.edits);
        }
    }
    const uint64_t n_surface = surface.edits.size();
    history::Replay r(surface);
    size_t applied = 0;
    const auto advance = [&](const size_t to) {
        while (applied < to) r.apply(surface.edits[applied++]);
    };
    using Tracked = Faces::Tracked;
    const auto lookup = [&r](
                            const Tets& tets,
                            const std::vector<uint64_t>& sid,
                            std::vector<Tracked>& out,
                            const uint64_t at) {
        std::map<uint64_t, Vid> local;
        for (Vid v = 0; v < Vid(sid.size()); ++v) {
            if (sid[v] == kNone) continue;
            if (sid[v] >= r.vertex_alive().size() || !r.vertex_alive()[sid[v]]) {
                log_and_throw_error(
                    "volume map: the volume history does not match the surface history: at "
                    "surface edit {} it names surface vertex {}, which the surface does not have",
                    at,
                    sid[v]);
            }
            local[sid[v]] = v;
        }
        std::set<Tri> seen;
        for (const Tet& t : tets) {
            for (const Tri& f : faces_of(t)) {
                if (!seen.insert(f).second) continue;
                if (sid[f[0]] == kNone || sid[f[1]] == kNone || sid[f[2]] == kNone) continue;
                std::array<uint64_t, 3> want = {{sid[f[0]], sid[f[1]], sid[f[2]]}};
                std::sort(want.begin(), want.end());
                for (const uint64_t fid : r.faces_of(sid[f[0]])) {
                    std::array<uint64_t, 3> c = r.faces()[fid];
                    std::array<uint64_t, 3> cs = c;
                    std::sort(cs.begin(), cs.end());
                    if (cs != want) continue;
                    out.push_back({f, fid, Tri{{local.at(c[0]), local.at(c[1]), local.at(c[2])}}});
                    break;
                }
            }
        }
    };
    for (const auto& e : m_volume.edits) {
        const uint64_t offset = m_volume.surface_edit_offset;
        if (offset > n_surface || e.first_edit > n_surface - offset ||
            e.n_edits > n_surface - offset - e.first_edit) {
            log_and_throw_error(
                "volume map: the volume history names surface edits up to {}, past the end of "
                "the surface history, at {}",
                offset + e.first_edit + e.n_edits,
                n_surface);
        }
        const size_t first = e.first_edit + offset;
        auto f = std::make_unique<Faces>();
        advance(first);
        lookup(e.tets, e.surface_before, f->before, first);
        advance(first + e.n_edits);
        lookup(e.tets_after(), e.surface_after, f->after, first + e.n_edits);
        for (auto* fs : {&f->before, &f->after}) {
            std::sort(fs->begin(), fs->end(), [](const Tracked& a, const Tracked& b) {
                return a.face < b.face;
            });
            fs->shrink_to_fit();
        }
        m_faces.push_back(std::move(f));
        // Its tets, each the way round the others are, at the positions the history holds
        // (exactly, where it holds exact ones)?
        {
            const EditGeometry g(e);
            if (g.overlap(0, e.tets) || g.overlap(1, e.tets_after())) ++m_shared->stats.inverted_ops;
        }
        Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
        Eigen::Vector3d hi = -lo;
        for (const auto& x : e.positions) {
            lo = lo.cwiseMin(x);
            hi = hi.cwiseMax(x);
        }
        for (const auto& [v, x] : e.moved) {
            lo = lo.cwiseMin(x);
            hi = hi.cwiseMax(x);
        }
        // and the exact positions, rounded, and a rounding more: a point on the box's side,
        // rounded, is still in it (the box only picks the points to look at)
        if (e.has_exact()) {
            for (const auto& Q : {e.exact_positions(), e.exact_positions_after()}) {
                for (const auto& x : Q) {
                    const Eigen::Vector3d d = to_d(x);
                    if (!d.allFinite()) continue;
                    lo = lo.cwiseMin(d);
                    hi = hi.cwiseMax(d);
                }
            }
        }
        const Eigen::Vector3d pad =
            Eigen::Vector3d::Constant(std::ldexp(std::max(lo.cwiseAbs().maxCoeff(), hi.cwiseAbs().maxCoeff()), -50));
        m_boxes.emplace_back(lo - pad, hi + pad);
    }
    m_shared->built.assign(m_volume.edits.size(), 0);
    if (!m_boxes.empty()) {
        m_grid_lo = m_boxes[0].first;
        m_grid_hi = m_boxes[0].second;
        std::vector<double> extent;
        for (const auto& [lo, hi] : m_boxes) {
            m_grid_lo = m_grid_lo.cwiseMin(lo);
            m_grid_hi = m_grid_hi.cwiseMax(hi);
            extent.push_back((hi - lo).maxCoeff());
        }
        std::nth_element(extent.begin(), extent.begin() + extent.size() / 2, extent.end());
        // not so small a cell that the grid has more than about 2^20 of them along an axis
        const double span = (m_grid_hi - m_grid_lo).maxCoeff();
        m_grid_cell = std::max({extent[extent.size() / 2], span / (1 << 20), 1e-300});
    }
}

VolumeMap::~VolumeMap() = default;
VolumeMap::VolumeMap(VolumeMap&&) noexcept = default;

std::optional<uint32_t> VolumeMap::region_of(std::vector<int64_t> tags) const
{
    std::sort(tags.begin(), tags.end());
    tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
    const auto& R = m_volume.regions;
    const auto it = std::find(R.begin(), R.end(), tags);
    if (it == R.end()) return std::nullopt;
    return uint32_t(it - R.begin());
}

std::optional<uint32_t> VolumeMap::region_of_groups(const std::set<std::string>& names) const
{
    // io::collect_tags lists the tets with no tag in a group "ambient", unless a tag has that
    // label: then they are in none
    const bool ambient_tag =
        std::any_of(m_volume.tag_names.begin(), m_volume.tag_names.end(), [](const auto& kv) {
            return kv.second == "ambient";
        });
    if (!ambient_tag && names == std::set<std::string>{"ambient"}) return region_of({});
    std::vector<int64_t> tags;
    for (const std::string& n : names) {
        const auto it = std::find_if(
            m_volume.tag_names.begin(),
            m_volume.tag_names.end(),
            [&n](const auto& kv) { return kv.second == n; });
        if (it == m_volume.tag_names.end()) return std::nullopt;
        tags.push_back(it->first);
    }
    return region_of(tags);
}

std::shared_ptr<const VolumeMap::OpMap> VolumeMap::op(const size_t k) const
{
    Shared& sh = *m_shared;
    {
        std::lock_guard<std::mutex> lock(sh.mutex);
        if (sh.built[k] == 2) return nullptr;
        if (const auto it = sh.kept.find(k); it != sh.kept.end()) {
            sh.recent.splice(sh.recent.begin(), sh.recent, it->second.at);
            return it->second.map;
        }
    }
    const auto& e = m_volume.edits[k];
    std::vector<const SurfaceMap::Cell*> cells;
    for (uint64_t d = 0; d < e.n_edits; ++d) {
        for (const auto* c : m_surface.cells_of(e.first_edit + m_volume.surface_edit_offset + d)) {
            cells.push_back(c);
        }
    }
    // Built outside the lock, which only the stats of its first build are added under.
    VolumeMapStats stats;
    std::shared_ptr<const OpMap> om;
    std::string why;
    try {
        om = Builder(e, *m_faces[k], std::move(cells), stats, m_options.collapse_atlas).build();
    } catch (const Fail& f) {
        why = f.what();
    } catch (const std::exception& x) {
        // what the history's checks let through: no reason to stop the other operations
        why = std::string("its data does not fit together: ") + x.what();
    }
    std::lock_guard<std::mutex> lock(sh.mutex);
    char& built = sh.built[k];
    if (!om) {
        if (built != 2) {
            ++sh.stats.failed;
            ++sh.stats.failures[why];
            built = 2;
        }
        return nullptr;
    }
    if (built == 0) {
        ++stats.built;
        add(sh.stats, stats);
        built = 1;
    }
    // kept, unless another thread built it meanwhile; the least recently used go past the cap
    if (m_options.cache_bytes > 0 && !sh.kept.count(k)) {
        sh.recent.push_front(k);
        const size_t n = om->bytes();
        sh.kept[k] = {om, n, sh.recent.begin()};
        sh.bytes += n;
        while (sh.bytes > m_options.cache_bytes && !sh.recent.empty()) {
            const auto it = sh.kept.find(sh.recent.back());
            sh.bytes -= it->second.bytes;
            sh.kept.erase(it);
            sh.recent.pop_back();
        }
    }
    return om;
}

void VolumeMap::build_all() const
{
    for (size_t k = 0; k < m_volume.edits.size(); ++k) op(k);
}

std::vector<std::string> VolumeMap::op_kinds(const size_t k) const
{
    std::vector<std::string> out;
    if (const auto om = op(k)) {
        for (const auto& p : om->pairs) out.push_back(p->kind);
    }
    return out;
}

std::vector<VolumeMap::ProbePoint>
VolumeMap::probe(const size_t k, const size_t samples, const unsigned seed) const
{
    std::vector<ProbePoint> out;
    const auto om = op(k);
    if (!om) return out;
    const auto& e = m_volume.edits[k];
    const Tets& Tb = e.tets;
    const Tets Ta = e.tets_after();
    const EditGeometry geo(e);
    const Positions& Pb = geo.X[0];
    std::vector<size_t> cand;
    for (size_t t = 0; t < Tb.size(); ++t) {
        for (const auto& p : om->pairs) {
            if (p->has(Tb[t], true)) {
                cand.push_back(t);
                break;
            }
        }
    }
    if (cand.empty()) return out;
    Eigen::Vector3d lo = Pb[Tb[0][0]], hi = lo;
    for (const Tet& t : Tb) {
        for (const Vid v : t) {
            lo = lo.cwiseMin(Pb[v]);
            hi = hi.cwiseMax(Pb[v]);
        }
    }
    const double size = (hi - lo).norm();
    const double eps = 1e-6 * size;
    // one point through the operation, as map() takes it; nothing if it is not in its tets or
    // a pair cannot map it
    const auto map1 = [&](const Eigen::Vector3d& x,
                          const bool forward,
                          std::vector<const Pair*>* used) -> std::optional<Eigen::Vector3d> {
        const Tets& T1 = forward ? Tb : Ta;
        const auto loc = geo.locate(forward ? 0 : 1, T1, x, [](size_t) { return true; });
        if (!loc || !(loc->min_coordinate >= -1e-9)) return std::nullopt;
        Tet t = T1[loc->tet];
        Eigen::Vector4d b = loc->b.cwiseMax(0.);
        b /= b.sum();
        try {
            om->apply(t, b, forward, used);
        } catch (const Fail&) {
            return std::nullopt;
        }
        return geo.place(forward ? 1 : 0, t, b);
    };
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.05, 1);
    std::uniform_int_distribution<size_t> pick(0, cand.size() - 1);
    for (size_t s = 0; s < samples; ++s) {
        const Tet& t = Tb[cand[pick(rng)]];
        Eigen::Vector4d w(u(rng), u(rng), u(rng), u(rng));
        w /= w.sum();
        Eigen::Vector3d x = Eigen::Vector3d::Zero();
        for (int c = 0; c < 4; ++c) x += w[c] * Pb[t[c]];
        std::vector<const Pair*> used;
        const auto y = map1(x, true, &used);
        if (!y) continue;
        Eigen::Matrix3d J;
        bool ok = true;
        for (int a = 0; a < 3 && ok; ++a) {
            const auto yp = map1(x + eps * Eigen::Vector3d::Unit(a), true, nullptr);
            const auto ym = map1(x - eps * Eigen::Vector3d::Unit(a), true, nullptr);
            ok = yp && ym;
            if (ok) J.col(a) = (*yp - *ym) / (2 * eps);
        }
        if (!ok) continue;
        const auto back = map1(*y, false, nullptr);
        ProbePoint p;
        std::set<std::string> kinds;
        for (const Pair* q : used) {
            kinds.insert(q->kind);
            p.fallback = p.fallback || !q->real;
        }
        for (const auto& kd : kinds) p.kinds += (p.kinds.empty() ? "" : "+") + kd;
        if (p.kinds.empty()) p.kinds = "none";
        const Eigen::Vector3d sv = J.jacobiSvd().singularValues();
        p.conformal = sv[2] > 0 ? sv[0] / sv[2] : std::numeric_limits<double>::infinity();
        p.det = J.determinant();
        p.roundtrip = back ? (*back - x).norm() / size : std::numeric_limits<double>::infinity();
        out.push_back(p);
    }
    return out;
}

std::string VolumeMap::trace(const size_t k, const Eigen::Vector3d& x) const
{
    std::ostringstream out;
    out.precision(17);
    const auto om = op(k);
    if (!om) return "no map";
    const auto& e = m_volume.edits[k];
    const Tets Ta = e.tets_after();
    const EditGeometry geo(e);
    std::optional<ExactPoint> carried;
    auto step = [&](const Eigen::Vector3d& p, const bool forward) -> std::optional<Eigen::Vector3d> {
        const Tets& T1 = forward ? e.tets : Ta;
        const auto loc = geo.locate(
            forward ? 0 : 1,
            T1,
            p,
            [](size_t) { return true; },
            carried ? &*carried : nullptr);
        if (!loc) {
            out << "  not located\n";
            return std::nullopt;
        }
        Tet t = T1[loc->tet];
        Eigen::Vector4d b = loc->b.cwiseMax(0.);
        b /= b.sum();
        out << "  " << (forward ? "forward" : "back") << ": in tet " << loc->tet << " (" << t[0] << " " << t[1]
            << " " << t[2] << " " << t[3] << ") b " << loc->b.transpose() << "\n";
        // every tet holding p exactly, and the orientation of each
        if (geo.exact || true) {
            const int side = forward ? 0 : 1;
            std::vector<ExactPoint> Q = geo.exact ? geo.Xq[side] : std::vector<ExactPoint>();
            if (!geo.exact) {
                for (const auto& v : geo.X[side]) Q.push_back({{Rat(v[0]), Rat(v[1]), Rat(v[2])}});
            }
            const ExactPoint pq = {{Rat(p[0]), Rat(p[1]), Rat(p[2])}};
            out << "    tets:";
            for (size_t q = 0; q < T1.size(); ++q) {
                const Tet& u = T1[q];
                out << " (" << u[0] << " " << u[1] << " " << u[2] << " " << u[3] << ")"
                    << (exact_det(Q[u[0]], Q[u[1]], Q[u[2]], Q[u[3]]).get_sign() > 0 ? "+" : "-");
            }
            out << "\n    op vertices:";
            for (const auto v : e.op_vertices) out << " " << v;
            out << "\n";
            for (size_t q = 0; q < T1.size(); ++q) {
                const Tet& u = T1[q];
                const Rat v = exact_det(Q[u[0]], Q[u[1]], Q[u[2]], Q[u[3]]);
                if (v.get_sign() == 0) continue;
                bool in = true;
                std::ostringstream bs;
                for (int c = 0; c < 4; ++c) {
                    std::array<ExactPoint, 4> w = {{Q[u[0]], Q[u[1]], Q[u[2]], Q[u[3]]}};
                    w[c] = pq;
                    const Rat l = exact_det(w[0], w[1], w[2], w[3]) / v;
                    in = in && l.get_sign() >= 0;
                    bs << " " << l.to_double();
                }
                if (in) out << "    exactly in tet " << q << " (" << u[0] << " " << u[1] << " " << u[2] << " " << u[3] << ") b" << bs.str() << "\n";
            }
        }
        std::vector<const Pair*> used;
        try {
            om->apply(t, b, forward, &used);
        } catch (const Fail& f) {
            out << "  fail: " << f.what() << "\n";
            return std::nullopt;
        }
        for (const Pair* q : used) {
            out << "    pair " << q->kind << (q->real ? " real" : " fallback");
            if (const auto* rp = dynamic_cast<const RadialPair*>(q)) {
                out << (rp->doubles ? ", doubles" : ", exact") << "; before: conditioning "
                    << rp->Sb->conditioning() << " margin " << rp->Sb->margin()
                    << (rp->Sb->centre_is_double() ? "" : " exact centre")
                    << (rp->Sb->off_doubles() ? " off doubles" : "") << "; after: conditioning "
                    << rp->Sa->conditioning() << " margin " << rp->Sa->margin()
                    << (rp->Sa->centre_is_double() ? "" : " exact centre")
                    << (rp->Sa->off_doubles() ? " off doubles" : "")
                    << (rp->Sb->exact_centre() == rp->Sa->exact_centre() ? "; one centre" : "; two centres");
            }
            out << "\n";
        }
        carried = geo.place_exact(forward ? 1 : 0, t, b);
        const Eigen::Vector3d y = to_d(*carried);
        {
            // how thin the tet the point lands in is: its volume over its longest edge cubed
            const Positions& P = geo.X[forward ? 1 : 0];
            double l = 0;
            for (int a = 0; a < 4; ++a) {
                for (int c = a + 1; c < 4; ++c) l = std::max(l, (P[t[a]] - P[t[c]]).norm());
            }
            const double vol = (P[t[1]] - P[t[0]]).dot((P[t[2]] - P[t[0]]).cross(P[t[3]] - P[t[0]])) / 6;
            out << "    lands in a tet of relative volume " << vol / (l * l * l) << "\n";
        }
        out << "    -> tet (" << t[0] << " " << t[1] << " " << t[2] << " " << t[3] << ") b " << b.transpose()
            << " at " << y.transpose() << "\n";
        return y;
    };
    out << "op " << k << " at " << x.transpose() << " (surface edits " << e.n_edits << ")\n";
    const auto y = step(x, true);
    if (!y) return out.str();
    const auto z = step(*y, false);
    if (z) out << "  back off by " << (*z - x).norm() << "\n";
    // the same at 2 doubles, exact coordinates through the pairs
    {
        const ExactPoint x0 = to_q(x);
        ExactPoint p = x0;
        for (const bool fw : {true, false}) {
            const Tets& T1 = fw ? e.tets : Ta;
            const auto lq = geo.locate_q(fw ? 0 : 1, T1, p, [](size_t) { return true; });
            if (!lq) {
                out << "  precise: not located\n";
                return out.str();
            }
            Tet t = T1[lq->first];
            QBary bq = lq->second;
            try {
                for (const auto& pr : om->pairs) {
                    if (!pr->has(t, fw)) continue;
                    if (const auto* rp = dynamic_cast<const RadialPair*>(pr.get())) {
                        out << "  precise pair " << rp->kind << (rp->cap.q ? ", exact cap" : ", cap in doubles")
                            << (rp->Sb == rp->Sa ? " shared" : "") << "\n";
                    } else {
                        out << "  precise pair " << pr->kind << "\n";
                    }
                }
                om->apply_q(t, bq, fw, 9);
            } catch (const Fail& f) {
                out << "  precise: fail " << f.what() << "\n";
                return out.str();
            }
            round_bary(bq, 9);
            p = geo.place_q(fw ? 1 : 0, t, bq);
            out << "  precise " << (fw ? "forward" : "back") << " -> (" << t[0] << " " << t[1] << " "
                << t[2] << " " << t[3] << ") b " << bary_d(bq).transpose() << "\n";
        }
        Rat d2(0.);
        for (int d = 0; d < 3; ++d) {
            const Rat e = p[d] - x0[d];
            d2 = d2 + e * e;
        }
        out << "  precise back off by " << std::sqrt(d2.to_double()) << " (exactly)\n";
    }
    return out.str();
}

VolumeMapStats VolumeMap::stats() const
{
    std::lock_guard<std::mutex> lock(m_shared->mutex);
    VolumeMapStats s = m_shared->stats;
    s.kept = m_shared->kept.size();
    s.kept_bytes = m_shared->bytes;
    return s;
}

std::vector<VolumePoint> VolumeMap::to_output(std::vector<VolumePoint> points) const
{
    return map(std::move(points), true);
}

std::vector<VolumePoint> VolumeMap::to_input(std::vector<VolumePoint> points) const
{
    return map(std::move(points), false);
}

namespace {

/// A point exactly: its doubles and further terms summed.
ExactPoint exact_of(const VolumePoint& p)
{
    ExactPoint q = to_q(p.position);
    for (const auto& t : p.tail) {
        for (int d = 0; d < 3; ++d) q[d] = q[d] + Rat(t[d]);
    }
    return q;
}

/// x as its rounding and `terms` doubles past it: position, then each term the rounding of
/// what is left (a nonoverlapping expansion).
void store(const ExactPoint& x, const size_t terms, VolumePoint& p)
{
    ExactPoint r = x;
    p.position = to_d(r);
    for (int d = 0; d < 3; ++d) r[d] = r[d] - Rat(p.position[d]);
    p.tail.clear();
    // exactly `terms` terms, zeros once what is left is zero: the count is the precision the
    // point is carried at when mapped again
    for (size_t k = 0; k < terms; ++k) {
        const Eigen::Vector3d t = to_d(r);
        p.tail.push_back(t);
        for (int d = 0; d < 3; ++d) r[d] = r[d] - Rat(t[d]);
    }
}

} // namespace

std::vector<VolumePoint> VolumeMap::map(std::vector<VolumePoint> pts, const bool forward) const
{
    // A point stored with L further terms is carried through the operations at K(L) doubles:
    // as doubles for L = 0, else with exact coordinates through each pair, rounded to L + 1
    // doubles between them (so a point mapped back with its terms takes the same path).
    // Certified, every point is tried as doubles first (still starting at its exact point, and
    // checked against it below): nearly all are in tets where doubles return them to it, and
    // one that does not is mapped again at its own precision at least.
    const auto K = [](const size_t L) { return L == 0 ? size_t(0) : L + 1; };
    const size_t min_level =
        (m_options.certify && m_options.source_accuracy < 0x1p-51) ? size_t(1) : size_t(0);
    std::vector<size_t> level(pts.size(), 0);
    std::vector<size_t> as_first(pts.size(), 0);
    // Certified, every pass -- the first and the map back that checks it -- is carried at two
    // doubles at least: the check then proves the map that to_input() will evaluate, not a
    // double-precision one whose rounding may cross a sliver the other does not.
    const auto carried = [&](const size_t L) {
        static const bool k0_dbg = std::getenv("WMTK_DBG_K0") != nullptr; // DBG
        return (m_options.certify && !k0_dbg) ? std::max(size_t(2), K(L)) : K(L); // DBG
    };
    for (size_t n = 0; n < pts.size(); ++n) {
        static const bool lvl_dbg = std::getenv("WMTK_DBG_LEVELREV") != nullptr; // DBG
        level[n] = m_options.certify
                       ? (pts[n].tail.empty() ? min_level
                          : lvl_dbg ? std::max(min_level, std::min(pts[n].tail.size(), size_t(2))) // DBG
                                    : std::max(min_level, size_t(1)))
                       : pts[n].tail.size();
        as_first[n] = carried(level[n]);
    }
    std::vector<std::optional<ExactPoint>> fin;
    std::vector<VolumePoint> out = map_once(pts, forward, fin, true, m_options.certify ? &as_first : nullptr);
    for (size_t n = 0; n < out.size(); ++n) {
        if (fin[n]) store(*fin[n], level[n], out[n]);
    }
    if (!m_options.certify) return out;
    // Checked by mapping the stored point back: one that does not return to the point it
    // started as, to source_accuracy of the diagonal, is mapped again a level more precisely
    // and stored with a term more.
    const double diagonal = (m_grid_hi - m_grid_lo).norm();
    const Rat acc2(std::pow(m_options.source_accuracy * diagonal, 2));
    std::vector<size_t> pending;
    for (size_t n = 0; n < out.size(); ++n) {
        if (fin[n]) pending.push_back(n);
    }
    VolumeMapStats seen;
    constexpr size_t kMostTerms = 8;
    while (!pending.empty()) {
        std::vector<VolumePoint> q;
        std::vector<size_t> prec;
        for (const size_t n : pending) {
            q.push_back(out[n]);
            prec.push_back(carried(level[n]));
        }
        std::vector<std::optional<ExactPoint>> back_exact;
        const std::vector<VolumePoint> back = map_once(q, !forward, back_exact, false, &prec);
        std::vector<size_t> missed;
        for (size_t m = 0; m < pending.size(); ++m) {
            const size_t n = pending[m];
            const ExactPoint b = back_exact[m] ? *back_exact[m] : exact_of(back[m]);
            const ExactPoint a = exact_of(pts[n]);
            Rat d2(0.);
            for (int d = 0; d < 3; ++d) {
                const Rat e = b[d] - a[d];
                d2 = d2 + e * e;
            }
            if (!(d2 <= acc2)) missed.push_back(n);
        }
        if (missed.empty()) break;
        // the missed points again, a level more precisely
        std::vector<VolumePoint> again;
        std::vector<size_t> again_prec, next;
        for (const size_t n : missed) {
            if (level[n] + 1 > kMostTerms) {
                ++seen.uncertified;
                continue;
            }
            level[n] = (level[n] == 0 && pts[n].tail.size() > 1)
                           ? size_t(1)
                           : std::max(level[n] + 1, pts[n].tail.size());
            again.push_back(pts[n]);
            again_prec.push_back(K(level[n]));
            next.push_back(n);
        }
        if (next.empty()) break;
        std::vector<std::optional<ExactPoint>> again_exact;
        const std::vector<VolumePoint> redo = map_once(again, forward, again_exact, false, &again_prec);
        for (size_t m = 0; m < next.size(); ++m) {
            const size_t n = next[m];
            out[n] = redo[m];
            if (again_exact[m]) {
                fin[n] = again_exact[m];
                store(*fin[n], level[n], out[n]);
            }
        }
        pending = std::move(next);
    }
    for (const auto& p : out) {
        if (!p.tail.empty()) {
            ++seen.tailed;
            seen.most_terms = std::max(seen.most_terms, p.tail.size());
        }
    }
    std::lock_guard<std::mutex> lock(m_shared->mutex);
    m_shared->stats.tailed += seen.tailed;
    m_shared->stats.uncertified += seen.uncertified;
    m_shared->stats.most_terms = std::max(m_shared->stats.most_terms, seen.most_terms);
    return out;
}

std::vector<VolumePoint> VolumeMap::map_once(
    std::vector<VolumePoint> pts,
    const bool forward,
    std::vector<std::optional<ExactPoint>>& exact_out,
    const bool count,
    const std::vector<size_t>* terms) const
{
    exact_out.assign(pts.size(), std::nullopt);
    if (pts.empty() || m_volume.edits.empty()) return pts;
    // A grid of the points in the operations' boxes, to find those in an operation's tets: a
    // point outside them all -- far off, or not a number -- is in none.
    const Eigen::Vector3d& lo = m_grid_lo;
    const double h = m_grid_cell;
    const auto inside = [&](const Eigen::Vector3d& x) {
        return (x.array() >= m_grid_lo.array()).all() && (x.array() <= m_grid_hi.array()).all();
    };
    struct KeyHash
    {
        size_t operator()(const std::array<int64_t, 3>& k) const
        {
            return size_t(k[0] * 73856093) ^ size_t(k[1] * 19349663) ^ size_t(k[2] * 83492791);
        }
    };
    const auto key = [&](const Eigen::Vector3d& x) {
        return std::array<int64_t, 3>{
            {int64_t(std::floor((x[0] - lo[0]) / h)),
             int64_t(std::floor((x[1] - lo[1]) / h)),
             int64_t(std::floor((x[2] - lo[2]) / h))}};
    };
    std::unordered_map<std::array<int64_t, 3>, std::vector<size_t>, KeyHash> grid;
    for (size_t n = 0; n < pts.size(); ++n) {
        if (inside(pts[n].position)) grid[key(pts[n].position)].push_back(n);
    }
    const auto move_point = [&](const size_t n, const Eigen::Vector3d& to) {
        auto& cell = grid[key(pts[n].position)];
        cell.erase(std::find(cell.begin(), cell.end(), n));
        pts[n].position = to;
        if (inside(to)) grid[key(to)].push_back(n);
    };

    // A point an operation with exact positions placed, exactly: the next such operation
    // locates it so. Its tets may be positive only exactly (tets around an application's
    // vertices not rounded yet can be 1e-17 of a regular one thick), which a rounded point may
    // be out of; between operations without exact positions it is its rounding.
    std::vector<std::optional<history::ExactPoint>> exact_at(pts.size());
    // The same, for a point a double-double step placed in a tet whose corners are at their
    // doubles: its coordinates as exact sums of doubles (dd::Expansion), so the next step needs
    // no rationals; exact_at is then not set, until a step needs it (materialize()).
    std::vector<std::optional<std::array<dd::Expansion, 3>>> exp_at(pts.size());
    const auto materialize = [&](const size_t n) {
        if (!exp_at[n]) return;
        exact_at[n] = ExactPoint{{dd::rational((*exp_at[n])[0]), dd::rational((*exp_at[n])[1]),
                                  dd::rational((*exp_at[n])[2])}};
        exp_at[n].reset();
    };
    std::vector<char> moved(pts.size(), 0);
    std::vector<uint32_t> fallback_reg(pts.size(), VolumePoint::kAnyRegion);
    // per point carried at K > 0 doubles: a bound on how far its last placement's rounding moved it
    std::vector<double> placed_err(pts.size(), 0.);
    // the precision each point is carried at: the caller's, else as many doubles as it has
    // (position and tail), else doubles alone
    std::vector<size_t> precision(pts.size(), 0);
    for (size_t n = 0; n < pts.size(); ++n) {
        precision[n] = terms ? (*terms)[n] : pts[n].tail.empty() ? 0 : pts[n].tail.size() + 1;
    }
    // a point given with further terms starts there, exactly
    for (size_t n = 0; n < pts.size(); ++n) {
        if (!pts[n].tail.empty() && pts[n].position.allFinite()) exact_at[n] = exact_of(pts[n]);
    }
    // this call's points' stats, added to the map's at its end
    VolumeMapStats seen;
    const size_t n_edits = m_volume.edits.size();
    for (size_t step = 0; step < n_edits; ++step) {
        const size_t k = forward ? step : n_edits - 1 - step;
        // the points in the box of its positions, before and after
        const auto& [blo, bhi] = m_boxes[k];
        const auto k0 = key(blo), k1 = key(bhi);
        std::vector<size_t> cand;
        for (int64_t a = k0[0]; a <= k1[0]; ++a) {
            for (int64_t b = k0[1]; b <= k1[1]; ++b) {
                for (int64_t c = k0[2]; c <= k1[2]; ++c) {
                    const auto it = grid.find({{a, b, c}});
                    if (it == grid.end()) continue;
                    for (const size_t n : it->second) {
                        const auto& x = pts[n].position;
                        if ((x.array() >= blo.array()).all() && (x.array() <= bhi.array()).all()) {
                            cand.push_back(n);
                        }
                    }
                }
            }
        }
        if (cand.empty()) continue;
        // its tets after it, only for an operation some point may be in
        const auto& e = m_volume.edits[k];
        std::vector<uint32_t> regions_after;
        const Tets tets_after = e.tets_after(&regions_after);
        const EditGeometry geo(e, true); // exact positions only where a step needs them
        const int s1 = forward ? 0 : 1, s2 = 1 - s1;
        const Tets& T1 = forward ? e.tets : tets_after;
        const std::vector<uint32_t>& R1 = forward ? e.regions : regions_after;
        const Tets& T2 = forward ? tets_after : e.tets;
        const std::vector<uint32_t>& R2 = forward ? regions_after : e.regions;
        std::map<Tet, uint32_t> region_after;
        for (size_t t = 0; t < T2.size(); ++t) region_after[sorted(T2[t])] = R2[t];
        std::shared_ptr<const OpMap> om;
        bool tried = false;
        // The point of tet t (side s2) with coordinates b (non-negative, summing to about one),
        // where t's corners are at their doubles: every coordinate but the largest as given
        // (rounded to doubles, or double-doubles), the largest one minus the others, so the
        // point is in t exactly; its coordinates exact sums of doubles. False (nothing set)
        // where a corner is off its double or a product would underflow.
        const auto place_expansion_dd = [&](const size_t n, const Tet& t, const std::array<dd::DD, 4>& bv) {
            for (int c = 0; c < 4; ++c) {
                if (!geo.at_double[s2][t[c]]) return false;
            }
            int m = 0;
            for (int c = 1; c < 4; ++c) {
                if (bv[c].hi > bv[m].hi) m = c;
            }
            dd::Expansion bm;
            bm.c.push_back(1.);
            for (int c = 0; c < 4; ++c) {
                if (c == m) continue;
                bm = dd::grow(bm, -bv[c].lo);
                bm = dd::grow(bm, -bv[c].hi);
            }
            std::array<dd::Expansion, 3> x;
            bool ok = bm.ok;
            for (int d = 0; d < 3 && ok; ++d) {
                for (int c = 0; c < 4; ++c) {
                    const double xc = geo.X[s2][t[c]][d];
                    x[d] = dd::sum(x[d], dd::scale(c == m ? bm : dd::of_dd(bv[c]), xc));
                }
                ok = x[d].ok;
            }
            if (!ok) return false;
            exp_at[n] = std::move(x);
            exact_at[n].reset();
            return true;
        };
        const auto place_expansion = [&](const size_t n, const Tet& t, const Eigen::Vector4d& b) {
            // normalized as place_exact() does (in doubles: the point moves by a rounding)
            double sum = 0;
            for (int c = 0; c < 4; ++c) sum += std::max(b[c], 0.);
            if (!(sum > 0) || !std::isfinite(sum)) return false;
            std::array<dd::DD, 4> bv;
            for (int c = 0; c < 4; ++c) bv[c] = dd::DD{std::max(b[c], 0.) / sum, 0};
            return place_expansion_dd(n, t, bv);
        };
        const auto exp_pos = [&](const size_t n) {
            Eigen::Vector3d y;
            for (int d = 0; d < 3; ++d) y[d] = dd::bounded((*exp_at[n])[d]).v.hi;
            return y;
        };
        // One point's step in double-doubles: 1 if done (the point placed, as exactly as the
        // exact step would, its bound added to placed_err), -1 if the point is provably in none of
        // the operation's tets (as the exact step finds), 0 if the bounds cannot decide some step
        // -- then nothing has changed, and the step is taken exactly.
        const auto dd_step = [&](const size_t n) -> int {
            const bool any = pts[n].region == VolumePoint::kAnyRegion;
            const auto accept = [&](size_t q) { return any || R1[q] == pts[n].region; };
            dd::Point pd;
            if (exp_at[n]) {
                for (int d = 0; d < 3; ++d) pd[d] = dd::bounded((*exp_at[n])[d]);
            } else {
                pd = dd::of(*exact_at[n]);
            }
            std::pair<size_t, DBary> loc;
            const int w = geo.locate_dd(s1, T1, pd, accept, loc);
            if (w < 0) {
                // the exact step's fallback for a caller's point given as doubles
                if (!moved[n] && pts[n].tail.empty() && geo.exact) return 0;
                return -1;
            }
            if (w == 0) return 0;
            if (!tried) {
                om = op(k);
                tried = true;
            }
            if (!om) return 0;
            const size_t bt = loc.first;
            Tet t = T1[bt];
            DBary b = loc.second;
            const Tet t0 = t;
            const int mapped = om->apply_dd(t, b, forward);
            if (mapped < 0) return 0;
            const auto it = region_after.find(sorted(t));
            if (it == region_after.end()) return 0;
            const bool is_identity =
                mapped == 0 && t == t0 &&
                std::all_of(t.begin(), t.end(), [&](Vid v) { return geo.stays(v); });
            // Verify the double-double output coordinates are tightly bounded before mutating
            // any point/stats state; if a sliver lost too many bits, fall back to exact GMP.
            int m = 0;
            std::array<dd::DD, 4> bv;
            double moved_by = 0;
            if (!is_identity) {
                for (int c = 1; c < 4; ++c) {
                    if (b[c].v.hi > b[m].v.hi) m = c;
                }
                double rest_hi = 0;
                for (int c = 0; c < 4; ++c) {
                    if (!std::isfinite(b[c].v.hi) || !std::isfinite(b[c].v.lo) ||
                        !std::isfinite(b[c].e)) {
                        return 0;
                    }
                    bv[c] = b[c].v.hi <= 0 ? dd::DD{0, 0} : b[c].v;
                    moved_by += b[c].e;
                    if (c != m) rest_hi += bv[c].hi;
                }
                if (!(moved_by <= 0x1p-65) || !(rest_hi < 1. - 0x1p-50)) return 0;
            }
            // p strictly inside one tet is in no tet of another region: not on an interface
            if (any) {
                if (geo.exact) {
                    pts[n].region = R1[bt];
                } else if (fallback_reg[n] == VolumePoint::kAnyRegion) {
                    fallback_reg[n] = R1[bt];
                }
            }
            const uint32_t cur_reg = (pts[n].region == VolumePoint::kAnyRegion) ? R1[bt] : pts[n].region;
            if (it->second != cur_reg) {
                ++seen.region_changed;
                if (!om->keeps_surface) pts[n].region = it->second;
            }
            if (is_identity) return 1;
            // the coordinates rounded to two doubles in the tet, as the exact step rounds them
            // (a double-double is two doubles; one below zero by its bound is the zero it may
            // be), then placed exactly
            const size_t K = precision[n];
            const Eigen::Vector3d old_pos = pts[n].position;
            Eigen::Vector3d new_pos;
            if (place_expansion_dd(n, t, bv)) {
                new_pos = exp_pos(n);
            } else {
                QBary bq;
                Rat rest(0.);
                for (int c = 0; c < 4; ++c) {
                    if (c == m) continue;
                    bq[c] = dd::exact(bv[c]);
                    rest = rest + bq[c];
                }
                bq[m] = Rat(1.) - rest;
                exact_at[n] = geo.place_q(s2, t, bq);
                exp_at[n].reset();
                new_pos = to_d(*exact_at[n]);
            }
            const Positions& P2 = geo.X[s2];
            double diam = 0;
            for (int a = 0; a < 4; ++a) {
                for (int c = a + 1; c < 4; ++c) diam = std::max(diam, (P2[t[a]] - P2[t[c]]).norm());
            }
            // the rounding as in the exact step, and how far the bounds let the coordinates be
            // off the exact image's: each coordinate's error moves the point by at most it times
            // the tet's longest edge (twice, for the largest coordinate taking up the others')
            placed_err[n] = dd::up(std::ldexp(diam, 5 - 53 * int(K)) + 2 * moved_by * diam);
            if (pts[n].region == VolumePoint::kAnyRegion &&
                (new_pos - old_pos).norm() > 1e-13 * std::max(1.0, old_pos.norm())) {
                pts[n].region = it->second;
            }
            move_point(n, new_pos);
            moved[n] = 1;
            return 1;
        };
        for (const size_t n : cand) {
            // the tet of the point's region holding it
            const bool any = pts[n].region == VolumePoint::kAnyRegion;
            const auto accept = [&](size_t t) { return any || R1[t] == pts[n].region; };
            // carried at K doubles (exact coordinates through the pairs), or as doubles (K 0)
            const size_t K = precision[n];
            size_t bt = 0;
            Eigen::Vector4d bb;
            QBary bq;
            if (K == 0) {
                const auto loc = geo.locate(
                    s1,
                    T1,
                    pts[n].position,
                    accept,
                    exact_at[n].has_value() || exp_at[n].has_value(),
                    [&]() -> const ExactPoint* {
                        materialize(n);
                        return &*exact_at[n];
                    },
                    [&]() -> dd::Point {
                        if (exp_at[n]) {
                            dd::Point q;
                            for (int d = 0; d < 3; ++d) q[d] = dd::bounded((*exp_at[n])[d]);
                            return q;
                        }
                        if (exact_at[n]) return dd::of(*exact_at[n]);
                        return dd::of(pts[n].position);
                    });
                if (!loc) continue;
                bt = loc->tet;
                bb = loc->b;
                if (!(loc->min_coordinate >= -1e-9)) continue; // not in the operation's tets
            } else {
                if (!exact_at[n] && !exp_at[n]) exact_at[n] = to_q(pts[n].position);
                // Carried at two doubles: the step in double-doubles first, where their bounds
                // decide every sign (Pair::map_dd), else exactly below.
                if (K == 2 && !dbg_off("step")) { // DBG
                    const int r = dd_step(n);
                    if (r > 0) {
                        ++seen.dd_steps;
                        continue;
                    }
                    if (r < 0) continue; // provably in none of the operation's tets
                    ++seen.exact_steps;
                }
                materialize(n);
                // a point as the caller gave it (position and tail) stands for the exact one
                // it was stored from, to within its last term's rounding: off a face of its
                // region's tets by at most that, it is in them
                // How far the point may be from the one it stands for: placed in this call, by
                // its last placement's rounding; given with terms, by its last term's rounding;
                // given as doubles, by theirs (half a unit in the last place of each coordinate).
                double slack = 0;
                if (moved[n]) {
                    slack = placed_err[n];
                } else if (!pts[n].tail.empty()) {
                    slack = std::sqrt(3.) * std::ldexp(pts[n].tail.back().cwiseAbs().maxCoeff(), -52);
                } else {
                    slack = std::sqrt(3.) * std::ldexp(pts[n].position.cwiseAbs().maxCoeff(), -52);
                }
                if (!geo.exact) {
                    // When the history stores only double vertex positions, unrecorded midpoint
                    // splits round inter-region face corners to doubles (~0.5 ulp).
                    slack = std::max(
                        slack,
                        std::sqrt(3.) *
                            std::ldexp(std::max(1.0, pts[n].position.cwiseAbs().maxCoeff()), -48));
                }
                auto lq = geo.locate_q(s1, T1, *exact_at[n], accept, slack);
                if (!lq && !moved[n] && pts[n].tail.empty() && geo.exact) {
                    // Given as doubles, a point of the mesh as a file of the doubles has it: in
                    // none of the tets at the exact positions, the tet at the doubles holding it,
                    // exactly -- and then the point of the same coordinates in that tet at the
                    // exact positions.
                    lq = geo.locate_at_doubles(s1, T1, *exact_at[n], accept);
                }
                if (!lq) continue;
                bt = lq->first;
                bq = std::move(lq->second);
            }
            const auto check_interface = [&]() {
                materialize(n);
                bool multi_reg = false;
                for (const uint32_t r : R1) {
                    if (r != R1[bt]) {
                        multi_reg = true;
                        break;
                    }
                }
                if (!multi_reg) return false;
                const ExactPoint xq = exact_at[n] ? *exact_at[n] : to_q(pts[n].position);
                if (geo.exact) {
                    return geo
                        .locate_q_strict(s1, T1, xq, [&](size_t q) { return R1[q] != R1[bt]; })
                        .has_value();
                }
                const double near_slack =
                    std::sqrt(3.) *
                    std::ldexp(std::max(1.0, pts[n].position.cwiseAbs().maxCoeff()), -46);
                return geo
                    .locate_q(s1, T1, xq, [&](size_t q) { return R1[q] != R1[bt]; }, near_slack)
                    .has_value();
            };
            if (any) {
                if (geo.exact) {
                    if (!check_interface()) {
                        pts[n].region = R1[bt];
                    } else if (fallback_reg[n] == VolumePoint::kAnyRegion) {
                        fallback_reg[n] = R1[bt];
                    }
                } else if (fallback_reg[n] == VolumePoint::kAnyRegion && !check_interface()) {
                    fallback_reg[n] = R1[bt];
                }
            }
            if (!tried) {
                om = op(k);
                tried = true;
            }
            if (!om) {
                ++seen.through_failed;
                continue;
            }
            Tet t = T1[bt];
            Eigen::Vector4d b = Eigen::Vector4d::Zero();
            if (K == 0) {
                b = bb.cwiseMax(0.);
                b /= b.sum();
            }
            const Tet t0 = t;
            bool mapped = false;
            try {
                mapped = K == 0 ? om->apply(t, b, forward) : om->apply_q(t, bq, forward, K);
            } catch (const Fail&) {
                ++seen.through_failed;
                continue;
            }
            const auto it = region_after.find(sorted(t));
            if (it == region_after.end()) {
                ++seen.through_failed;
                continue;
            }
            const uint32_t cur_reg = (pts[n].region == VolumePoint::kAnyRegion) ? R1[bt] : pts[n].region;
            if (it->second != cur_reg) {
                ++seen.region_changed;
                // a map that does not keep the surface takes the point into another region:
                // it is in that one now, for the operations that follow
                if (!om->keeps_surface) pts[n].region = it->second;
            }
            // in a tet no pair maps and whose corners stay: the point stays, exactly
            if (!mapped && t == t0 &&
                std::all_of(t.begin(), t.end(), [&](Vid v) { return geo.stays(v); })) {
                continue;
            }
            const Eigen::Vector3d old_pos = pts[n].position;
            const bool pre_on_interface =
                (pts[n].region == VolumePoint::kAnyRegion) ? check_interface() : false;
            // placed exactly, at the exact positions (or the doubles, exactly): the next
            // operation locates the point so, whatever thin tets it lands in
            if (K == 0) {
                // at doubles' corners, the coordinates as round_bary() makes them -- all but the
                // largest the doubles, the largest one minus the others -- the point an exact
                // sum of doubles; else exactly at the exact positions
                if (dbg_off("place") || !place_expansion(n, t, b)) exact_at[n] = geo.place_exact(s2, t, b); // DBG
            } else {
                // the coordinates rounded to K doubles in the tet (non-negative, so the point
                // stays in it, and in its region), then placed exactly: never rounded in space
                round_bary(bq, K);
                exact_at[n] = geo.place_q(s2, t, bq);
                // how far rounding the coordinates to K doubles can have moved it: each by a
                // relative 2^-53K of at most 1, the sum renormalized -- at most 2^(5-53K) of
                // the tet's longest edge. The next operation may find it out of its region's
                // tets by that much (a point on a face between regions), and no more.
                const Positions& P2 = geo.X[s2];
                double diam = 0;
                for (int a = 0; a < 4; ++a) {
                    for (int c = a + 1; c < 4; ++c) diam = std::max(diam, (P2[t[a]] - P2[t[c]]).norm());
                }
                placed_err[n] = std::ldexp(diam, 5 - 53 * int(K));
            }
            const Eigen::Vector3d new_pos = exp_at[n] ? exp_pos(n) : to_d(*exact_at[n]);
            if (pts[n].region == VolumePoint::kAnyRegion && !pre_on_interface &&
                (new_pos - old_pos).norm() > 1e-13 * std::max(1.0, old_pos.norm())) {
                pts[n].region = it->second;
            }
            move_point(n, new_pos);
            moved[n] = 1;
        }
        seen.exact_locates += geo.n_exact_locates;
    }
    for (size_t n = 0; n < pts.size(); ++n) {
        if (!moved[n] && pts[n].region == VolumePoint::kAnyRegion &&
            fallback_reg[n] != VolumePoint::kAnyRegion) {
            pts[n].region = fallback_reg[n];
        }
    }
    if (count) {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        add(m_shared->stats, seen);
    }
    for (size_t n = 0; n < pts.size(); ++n) {
        materialize(n);
        if (moved[n]) exact_out[n] = std::move(exact_at[n]);
    }
    return pts;
}

// ------------------------------------------------------------------ surfaces

namespace {

/// Whether a, b, c are on one line, exactly.
bool collinear(const QPoint& a, const QPoint& b, const QPoint& c)
{
    Rat ab[3], ac[3];
    for (int d = 0; d < 3; ++d) {
        ab[d] = b[d] - a[d];
        ac[d] = c[d] - a[d];
    }
    return !(ab[1] * ac[2] - ab[2] * ac[1]).get_sign() && !(ab[2] * ac[0] - ab[0] * ac[2]).get_sign() &&
           !(ab[0] * ac[1] - ab[1] * ac[0]).get_sign();
}

/// A planar polygon (its corners in order; nearly convex, with straight runs of its boundary
/// and corners a rounding pushed a hair in or out) into triangles on its corners alone, by ear
/// clipping, exactly: in the coordinate plane its normal (Newell's) is most along, a corner is
/// cut off only if it turns the polygon's way (no flat or folded triangle) and no other corner
/// is in or on its triangle (none inside the new diagonal: no T-junction); the least such corner
/// first (a canonical choice). A simple polygon always has two ears.
std::vector<std::array<uint32_t, 3>> triangulate_convex(std::vector<uint32_t> v, const std::vector<QPoint>& pos)
{
    std::vector<std::array<uint32_t, 3>> out;
    const size_t n0 = v.size();
    if (n0 < 3) return out;
    constexpr double eps_tc = std::numeric_limits<double>::epsilon();
    std::vector<Eigen::Vector3d> dv(n0);
    for (size_t i = 0; i < n0; ++i) dv[i] = to_d(pos[v[i]]);

    Eigen::Vector3d dN = Eigen::Vector3d::Zero();
    double n_err = 0.0;
    for (size_t i = 0; i < n0; ++i) {
        const Eigen::Vector3d& p = dv[i];
        const Eigen::Vector3d& q = dv[(i + 1) % n0];
        const Eigen::Vector3d cr = p.cross(q);
        dN += cr;
        const double M = std::max(p.cwiseAbs().maxCoeff(), q.cwiseAbs().maxCoeff());
        n_err +=
            16.0 * eps_tc * M * M + 4.0 * eps_tc * double(n0) * cr.cwiseAbs().maxCoeff() + 1e-290;
    }
    int k = 0;
    for (int d = 1; d < 3; ++d) {
        if (std::abs(dN[d]) > std::abs(dN[k])) k = d;
    }
    int s = 0;
    double other_max = 0.0;
    for (int d = 0; d < 3; ++d) {
        if (d != k) other_max = std::max(other_max, std::abs(dN[d]) + n_err);
    }
    if (std::abs(dN[k]) - n_err > other_max && std::abs(dN[k]) > 2.0 * n_err) {
        s = dN[k] > 0.0 ? 1 : -1;
    } else {
        Rat N[3] = {Rat(0.), Rat(0.), Rat(0.)};
        for (size_t i = 0; i < n0; ++i) {
            const QPoint& p = pos[v[i]];
            const QPoint& q = pos[v[(i + 1) % n0]];
            N[0] = N[0] + (p[1] * q[2] - p[2] * q[1]);
            N[1] = N[1] + (p[2] * q[0] - p[0] * q[2]);
            N[2] = N[2] + (p[0] * q[1] - p[1] * q[0]);
        }
        k = 0;
        for (int d = 1; d < 3; ++d) {
            if (abs(N[d]) > abs(N[k])) k = d;
        }
        s = N[k].get_sign();
        if (s == 0) return out;
    }
    const int u = (k + 1) % 3, w2 = (k + 2) % 3;
    struct TcMpz
    {
        mpz_t z[8];
        TcMpz()
        {
            for (auto& x : z) mpz_init(x);
        }
        ~TcMpz()
        {
            for (auto& x : z) mpz_clear(x);
        }
    } sc;
    const auto diff_num = [](mpz_t dst, const Rat& b, const Rat& a) {
        mpz_mul(dst, mpq_numref(b.value), mpq_denref(a.value));
        mpz_submul(dst, mpq_numref(a.value), mpq_denref(b.value));
    };
    const auto turn = [&](const size_t ia, const size_t ib, const size_t ic) -> int {
        const Eigen::Vector3d &dA = dv[ia], &dB = dv[ib], &dC = dv[ic];
        const double ux = dB[u] - dA[u], uy = dB[w2] - dA[w2];
        const double vx = dC[u] - dA[u], vy = dC[w2] - dA[w2];
        const double cr = double(s) * (ux * vy - uy * vx);
        const double M = std::max(
            {dA.cwiseAbs().maxCoeff(), dB.cwiseAbs().maxCoeff(), dC.cwiseAbs().maxCoeff()});
        const double un = std::hypot(ux, uy), vn = std::hypot(vx, vy);
        const double tol = 32.0 * eps_tc * (un * vn + M * (un + vn)) + 1e-285;
        if (cr > tol) return 1;
        if (cr < -tol) return -1;
        const QPoint &A = pos[v[ia]], &B = pos[v[ib]], &C = pos[v[ic]];
        diff_num(sc.z[0], B[u], A[u]);
        diff_num(sc.z[1], C[w2], A[w2]);
        diff_num(sc.z[2], B[w2], A[w2]);
        diff_num(sc.z[3], C[u], A[u]);
        mpz_mul(sc.z[4], sc.z[0], sc.z[1]);
        mpz_mul(sc.z[5], mpq_denref(B[w2].value), mpq_denref(C[u].value));
        mpz_mul(sc.z[6], sc.z[4], sc.z[5]);
        mpz_mul(sc.z[4], sc.z[2], sc.z[3]);
        mpz_mul(sc.z[5], mpq_denref(B[u].value), mpq_denref(C[w2].value));
        mpz_mul(sc.z[7], sc.z[4], sc.z[5]);
        const int cmp = mpz_cmp(sc.z[6], sc.z[7]);
        return s * (cmp > 0 ? 1 : (cmp < 0 ? -1 : 0));
    };
    std::vector<size_t> lv(n0);
    for (size_t i = 0; i < n0; ++i) lv[i] = i;
    while (lv.size() > 3) {
        const size_t n = lv.size();
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            if (best != n && v[lv[i]] >= v[lv[best]]) continue;
            const size_t ia = lv[(i + n - 1) % n], ib = lv[i], ic = lv[(i + 1) % n];
            const uint32_t a = v[ia], b = v[ib], c = v[ic];
            if (turn(ia, ib, ic) <= 0) continue;
            bool clear = true;
            for (size_t j = 0; j < n && clear; ++j) {
                const size_t ix = lv[j];
                const uint32_t x = v[ix];
                if (x == a || x == b || x == c) continue;
                clear = !(turn(ia, ib, ix) >= 0 && turn(ib, ic, ix) >= 0 && turn(ic, ia, ix) >= 0);
            }
            if (!clear) continue;
            best = i;
        }
        if (best == n) break;
        out.push_back({{v[lv[(best + n - 1) % n]], v[lv[best]], v[lv[(best + 1) % n]]}});
        lv.erase(lv.begin() + long(best));
    }
    if (lv.size() == 3) {
        if (turn(lv[0], lv[1], lv[2]) > 0) out.push_back({{v[lv[0]], v[lv[1]], v[lv[2]]}});
    } else if (lv.size() > 3) {
        for (size_t i = 1; i + 1 < lv.size(); ++i) {
            if (!collinear(pos[v[lv[0]]], pos[v[lv[i]]], pos[v[lv[i + 1]]])) {
                out.push_back({{v[lv[0]], v[lv[i]], v[lv[i + 1]]}});
            }
        }
    }
    return out;
}

using CertDP = std::array<double, 3>;
constexpr double kCertU = 1.0 / 9007199254740992.0; // 2^-53

std::pair<double, double> cert_orient3_val_bound(
    const CertDP& a,
    const CertDP& b,
    const CertDP& c,
    const CertDP& p,
    const double err)
{
    double u[3], v[3], w[3], L = 0;
    for (int d = 0; d < 3; ++d) {
        u[d] = b[d] - a[d];
        v[d] = c[d] - a[d];
        w[d] = p[d] - a[d];
        L = std::max({L, std::abs(u[d]), std::abs(v[d]), std::abs(w[d])});
    }
    if (!(L >= 1e-60 && L <= 1e95)) return {0.0, 1e300};
    const double eb = 2.01 * err + 3 * kCertU * L;
    const double bound = 18 * (L + eb) * (L + eb) * eb + 64 * kCertU * L * L * L;
    const double f = u[0] * (v[1] * w[2] - v[2] * w[1]) +
                     u[1] * (v[2] * w[0] - v[0] * w[2]) +
                     u[2] * (v[0] * w[1] - v[1] * w[0]);
    return {f, bound};
}

int cert_orient3_d(
    const CertDP& a,
    const CertDP& b,
    const CertDP& c,
    const CertDP& p,
    const double err)
{
    const auto [f, bound] = cert_orient3_val_bound(a, b, c, p, err);
    return f > bound ? 1 : (f < -bound ? -1 : 0);
}

std::pair<double, double> cert_orient2_val_bound(
    const std::array<double, 2>& a,
    const std::array<double, 2>& b,
    const std::array<double, 2>& c,
    const double err)
{
    const double u0 = b[0] - a[0], u1 = b[1] - a[1];
    const double v0 = c[0] - a[0], v1 = c[1] - a[1];
    const double L = std::max({std::abs(u0), std::abs(u1), std::abs(v0), std::abs(v1)});
    if (!(L >= 1e-140 && L <= 1e140)) return {0.0, 1e300};
    const double eb = 2.01 * err + 3 * kCertU * L;
    const double bound = 6 * (L + eb) * eb + 8 * kCertU * L * L;
    const double f = u0 * v1 - u1 * v0;
    return {f, bound};
}

int cert_orient2_d(
    const std::array<double, 2>& a,
    const std::array<double, 2>& b,
    const std::array<double, 2>& c,
    const double err)
{
    const auto [f, bound] = cert_orient2_val_bound(a, b, c, err);
    return f > bound ? 1 : (f < -bound ? -1 : 0);
}

bool cert_sep_edge_2d(
    const std::array<double, 2>& u,
    const std::array<double, 2>& v,
    const std::array<double, 2>& w,
    const std::array<double, 2>& p,
    const std::array<double, 2>& q,
    const double err)
{
    const auto [fw, bw] = cert_orient2_val_bound(u, v, w, err);
    const auto [fp, bp] = cert_orient2_val_bound(u, v, p, err);
    const auto [fq, bq] = cert_orient2_val_bound(u, v, q, err);
    if (bw >= 1e200 || bp >= 1e200 || bq >= 1e200) return false;
    const double tri_lo = std::min(0.0, fw - bw), tri_hi = std::max(0.0, fw + bw);
    const double seg_lo = std::min(fp - bp, fq - bq), seg_hi = std::max(fp + bp, fq + bq);
    return seg_lo > tri_hi || seg_hi < tri_lo;
}

std::array<double, 2> cert_proj_d(const CertDP& p, const int drop)
{
    if (drop == 0) return {{p[1], p[2]}};
    if (drop == 1) return {{p[0], p[2]}};
    return {{p[0], p[1]}};
}

int cert_best_drop_d(const CertDP& a, const CertDP& b, const CertDP& c)
{
    const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const double nx = std::abs(uy * vz - uz * vy);
    const double ny = std::abs(uz * vx - ux * vz);
    const double nz = std::abs(ux * vy - uy * vx);
    return (nx >= ny && nx >= nz) ? 0 : (ny >= nz ? 1 : 2);
}

bool cert_disjoint_d(
    const CertDP& pd,
    const CertDP& qd,
    const CertDP& ad,
    const CertDP& bd,
    const CertDP& cd,
    const double err)
{
    for (int d = 0; d < 3; ++d) {
        const double lo_pq = std::min(pd[d], qd[d]), hi_pq = std::max(pd[d], qd[d]);
        const double lo_t = std::min({ad[d], bd[d], cd[d]}), hi_t = std::max({ad[d], bd[d], cd[d]});
        const double scale = std::max({std::abs(lo_pq), std::abs(hi_pq), std::abs(lo_t), std::abs(hi_t)});
        const double tol = 2.01 * err + 4 * kCertU * scale;
        if (lo_pq - hi_t > tol || lo_t - hi_pq > tol) return true;
    }
    {
        auto [fp, bp] = cert_orient3_val_bound(ad, bd, cd, pd, err);
        auto [fq, bq] = cert_orient3_val_bound(ad, bd, cd, qd, err);
        if ((fp > bp && fq > bq) || (fp < -bp && fq < -bq)) return true;
        if (bp < 1e200 && bq < 1e200) {
            const double sgn_d = fp < fq ? -1.0 : 1.0;
            const double df = sgn_d * (fp - fq);
            const double db = 1.02 * (bp + bq) + 4 * kCertU * (std::abs(fp) + std::abs(fq));
            if (df > db) {
                const double d_lo = df - db, d_hi = df + db;
                const double n_lo = sgn_d * fp - 1.02 * bp, n_hi = sgn_d * fp + 1.02 * bp;
                if (n_hi < 0.0 || n_lo > d_hi) return true;
                double t_lo = (n_lo >= 0.0 ? n_lo / d_hi : n_lo / d_lo);
                double t_hi = (n_hi >= 0.0 ? n_hi / d_lo : n_hi / d_hi);
                const double pad_t = 4 * kCertU * (1.0 + std::max(std::abs(t_lo), std::abs(t_hi)));
                t_lo = std::max(0.0, t_lo - pad_t);
                t_hi = std::min(1.0, t_hi + pad_t);
                if (t_lo > t_hi) return true;
                const double tm = 0.5 * (t_lo + t_hi);
                CertDP md;
                double span = 0, mag = 0;
                for (int d = 0; d < 3; ++d) {
                    md[d] = pd[d] + tm * (qd[d] - pd[d]);
                    span = std::max(span, std::abs(qd[d] - pd[d]));
                    mag = std::max({mag, std::abs(pd[d]), std::abs(qd[d])});
                }
                const double err_m =
                    std::max(err, 1.02 * err + 0.52 * (t_hi - t_lo) * span + 8 * kCertU * mag);
                for (int d = 0; d < 3; ++d) {
                    const double lo_t = std::min({ad[d], bd[d], cd[d]});
                    const double hi_t = std::max({ad[d], bd[d], cd[d]});
                    const double tol_m =
                        err_m + 1.02 * err +
                        4 * kCertU * std::max({std::abs(md[d]), std::abs(lo_t), std::abs(hi_t)});
                    if (md[d] - hi_t > tol_m || lo_t - md[d] > tol_m) return true;
                }
                const int drop = cert_best_drop_d(ad, bd, cd);
                const auto Ad = cert_proj_d(ad, drop), Bd = cert_proj_d(bd, drop), Cd = cert_proj_d(cd, drop);
                const auto Md = cert_proj_d(md, drop);
                const double em2 = std::max(err, err_m);
                if (cert_sep_edge_2d(Ad, Bd, Cd, Md, Md, em2) ||
                    cert_sep_edge_2d(Bd, Cd, Ad, Md, Md, em2) ||
                    cert_sep_edge_2d(Cd, Ad, Bd, Md, Md, em2)) {
                    return true;
                }
            }
        }
    }
    {
        const int d0 = cert_best_drop_d(ad, bd, cd);
        for (int step = 0; step < 3; ++step) {
            const int drop = (d0 + step) % 3;
            const auto Ad = cert_proj_d(ad, drop), Bd = cert_proj_d(bd, drop), Cd = cert_proj_d(cd, drop);
            const auto Pd = cert_proj_d(pd, drop), Qd = cert_proj_d(qd, drop);
            if (cert_sep_edge_2d(Ad, Bd, Cd, Pd, Qd, err) ||
                cert_sep_edge_2d(Bd, Cd, Ad, Pd, Qd, err) ||
                cert_sep_edge_2d(Cd, Ad, Bd, Pd, Qd, err)) {
                return true;
            }
            const int sa = cert_orient2_d(Pd, Qd, Ad, err);
            if (sa != 0 && sa == cert_orient2_d(Pd, Qd, Bd, err) && sa == cert_orient2_d(Pd, Qd, Cd, err)) {
                return true;
            }
        }
    }
    return false;
}

bool cert_scale_rel_vecs(CertDP* out_v, const QPoint* rel, const int n, double& err_out)
{
    double max_r = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
            const double r = rel[i][d].to_double();
            out_v[i][d] = r;
            max_r = std::max(max_r, std::abs(r));
        }
    }
    if (!(max_r >= 1e-290 && max_r <= 1e290)) return false;
    int exp = 0;
    std::frexp(max_r, &exp);
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) out_v[i][d] = std::ldexp(out_v[i][d], -exp);
    }
    err_out = 2 * kCertU + std::max(4e-308, std::ldexp(4e-308, -exp));
    return true;
}

bool cert_scale_dd_vecs(
    CertDP* out_v,
    const std::vector<CertDP>& D1,
    const std::vector<CertDP>& D2,
    const std::vector<double>& E2,
    const uint32_t ref,
    const uint32_t* ids,
    const int n,
    double& err_out)
{
    if (D2.empty()) return false;
    double max_r = 0.0, raw_err = 0.0;
    const CertDP& d_ref = D1[ref];
    const CertDP& d2_ref = D2[ref];
    const double e2_ref = E2[ref];
    for (int i = 0; i < n; ++i) {
        const uint32_t w = ids[i];
        const CertDP& d_w = D1[w];
        const CertDP& d2_w = D2[w];
        const double e2_sum = 1.02 * (E2[w] + e2_ref);
        for (int d = 0; d < 3; ++d) {
            const double a = d_w[d], b = -d_ref[d];
            const double s = a + b;
            const double z = s - a;
            const double eg = (a - (s - z)) + (b - z);
            const double l = d2_w[d] - d2_ref[d];
            const double dr = s + (eg + l);
            out_v[i][d] = dr;
            max_r = std::max(max_r, std::abs(dr));
            raw_err = std::max(
                raw_err,
                1.02 * kCertU * std::abs(dr) +
                    2.02 * kCertU * (std::abs(eg) + std::abs(d2_w[d]) + std::abs(d2_ref[d])) +
                    e2_sum);
        }
    }
    if (!(max_r >= 1e-290 && max_r <= 1e290) || !(raw_err < 1e-3 * max_r)) return false;
    int exp = 0;
    std::frexp(max_r, &exp);
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) out_v[i][d] = std::ldexp(out_v[i][d], -exp);
    }
    err_out = 1.02 * std::ldexp(raw_err, -exp) + 4e-308;
    return true;
}

bool cert_inside_segment(const QPoint& a, const QPoint& b, const QPoint& w)
{
    QPoint ab, aw;
    for (int d = 0; d < 3; ++d) {
        ab[d] = b[d] - a[d];
        aw[d] = w[d] - a[d];
    }
    if ((ab[1] * aw[2] - ab[2] * aw[1]).get_sign() != 0 ||
        (ab[2] * aw[0] - ab[0] * aw[2]).get_sign() != 0 ||
        (ab[0] * aw[1] - ab[1] * aw[0]).get_sign() != 0) {
        return false;
    }
    const Rat dt = ab[0] * aw[0] + ab[1] * aw[1] + ab[2] * aw[2];
    const Rat nn = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    return dt.get_sign() > 0 && dt < nn;
}

template <typename XAt, typename DAt>
bool cert_triangles_meet(
    const std::array<uint32_t, 3>& s,
    const std::array<uint32_t, 3>& t,
    XAt&& x_at,
    DAt&& d_at,
    const double err,
    const std::vector<CertDP>* d1_opt = nullptr,
    const std::vector<CertDP>* d2_opt = nullptr,
    const std::vector<double>* e2_opt = nullptr)
{
    std::array<uint32_t, 3> shared_v = {{0, 0, 0}};
    size_t n_shared = 0;
    for (const uint32_t a : s) {
        for (const uint32_t b : t) {
            if (a == b) shared_v[n_shared++] = a;
        }
    }
    if (n_shared >= 3) return false;
    const auto allowed = [&](const QPoint& x) {
        if (n_shared == 0) return false;
        if (n_shared == 1) return QPointEq()(x, x_at(shared_v[0]));
        const QPoint& pa = x_at(shared_v[0]);
        const QPoint& pb = x_at(shared_v[1]);
        return QPointEq()(x, pa) || QPointEq()(x, pb) || cert_inside_segment(pa, pb, x);
    };
    const auto in_tri_v = [](const std::array<uint32_t, 3>& tri, const uint32_t v) -> int {
        for (int i = 0; i < 3; ++i) {
            if (tri[i] == v) return i;
        }
        return -1;
    };
    const auto qsub = [](const QPoint& a, const QPoint& b) {
        return QPoint{{a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
    };
    const auto qproj = [](const QPoint& p, const int drop) -> std::array<Rat, 2> {
        if (drop == 0) return {{p[1], p[2]}};
        if (drop == 1) return {{p[0], p[2]}};
        return {{p[0], p[1]}};
    };
    const auto seg_tri = [&](const uint32_t ip,
                             const uint32_t iq,
                             const uint32_t ia,
                             const uint32_t ib,
                             const uint32_t ic) -> bool {
        const CertDP pd = d_at(ip), qd = d_at(iq);
        const CertDP ad = d_at(ia), bd = d_at(ib), cd = d_at(ic);
        if (cert_disjoint_d(pd, qd, ad, bd, cd, err)) return false;
        if (d1_opt && d2_opt && e2_opt) {
            const uint32_t ids[4] = {ib, ic, ip, iq};
            CertDP sr_dd[4];
            double err_dd = 0.0;
            if (cert_scale_dd_vecs(sr_dd, *d1_opt, *d2_opt, *e2_opt, ia, ids, 4, err_dd)) {
                const CertDP zero = {{0.0, 0.0, 0.0}};
                if (cert_disjoint_d(sr_dd[2], sr_dd[3], zero, sr_dd[0], sr_dd[1], err_dd)) {
                    return false;
                }
            }
        }
        const QPoint& p = x_at(ip);
        const QPoint& q = x_at(iq);
        const QPoint& a = x_at(ia);
        const QPoint& b = x_at(ib);
        const QPoint& c = x_at(ic);
        const QPoint ba = qsub(b, a), ca = qsub(c, a), pa = qsub(p, a), qa = qsub(q, a);
        {
            const QPoint rel[4] = {ba, ca, pa, qa};
            CertDP sr[4];
            double err_sr = 0.0;
            if (cert_scale_rel_vecs(sr, rel, 4, err_sr)) {
                const CertDP zero = {{0.0, 0.0, 0.0}};
                if (cert_disjoint_d(sr[2], sr[3], zero, sr[0], sr[1], err_sr)) return false;
            }
        }
        const QPoint nrm = {{
            ba[1] * ca[2] - ba[2] * ca[1],
            ba[2] * ca[0] - ba[0] * ca[2],
            ba[0] * ca[1] - ba[1] * ca[0]}};
        const Rat dp = nrm[0] * pa[0] + nrm[1] * pa[1] + nrm[2] * pa[2];
        const Rat dq = nrm[0] * qa[0] + nrm[1] * qa[1] + nrm[2] * qa[2];
        const int sp = dp.get_sign(), sq = dq.get_sign();
        if (sp * sq > 0) return false;
        const Rat m0 = abs(nrm[0]), m1 = abs(nrm[1]), m2 = abs(nrm[2]);
        const int drop = (m0 >= m1 && m0 >= m2) ? 0 : (m1 >= m2 ? 1 : 2);
        const auto A = qproj(a, drop), B = qproj(b, drop), C = qproj(c, drop);
        const int o = ((B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])).get_sign();
        if (o == 0) return false;
        if (sp != 0 || sq != 0) {
            const Rat denom = dp - dq;
            const int sdo = denom.get_sign() * o;
            const auto P = qproj(p, drop), R = qproj(q, drop);
            const auto edge_ok = [&](const std::array<Rat, 2>& u, const std::array<Rat, 2>& w) {
                const Rat op = (w[0] - u[0]) * (P[1] - u[1]) - (w[1] - u[1]) * (P[0] - u[0]);
                const Rat oq = (w[0] - u[0]) * (R[1] - u[1]) - (w[1] - u[1]) * (R[0] - u[0]);
                return ((-dq) * op + dp * oq).get_sign() * sdo >= 0;
            };
            if (!edge_ok(A, B) || !edge_ok(B, C) || !edge_ok(C, A)) return false;
            const Rat tau = dp / denom;
            QPoint x;
            for (int d = 0; d < 3; ++d) x[d] = p[d] + tau * (q[d] - p[d]);
            return !allowed(x);
        }
        const auto P = qproj(p, drop), R = qproj(q, drop);
        Rat t0(0.), t1(1.);
        const std::array<std::array<Rat, 2>, 3> V = {{A, B, C}};
        const Rat qo = o > 0 ? Rat(1.) : Rat(-1.);
        for (int ei = 0; ei < 3; ++ei) {
            const auto& u = V[ei];
            const auto& w = V[(ei + 1) % 3];
            const auto fn = [&](const std::array<Rat, 2>& x) -> Rat {
                return qo * ((w[0] - u[0]) * (x[1] - u[1]) - (w[1] - u[1]) * (x[0] - u[0]));
            };
            const Rat f0 = fn(P), f1 = fn(R);
            if (f0.get_sign() < 0 && f1.get_sign() < 0) return false;
            if (f0.get_sign() >= 0 && f1.get_sign() >= 0) continue;
            const Rat tau = f0 / (f0 - f1);
            if (f0.get_sign() < 0) {
                if (tau > t0) t0 = tau;
            } else {
                if (tau < t1) t1 = tau;
            }
        }
        if (t0 > t1) return false;
        const Rat half(0.5);
        for (const Rat& tau : {t0, t1, (t0 + t1) * half}) {
            QPoint x;
            for (int d = 0; d < 3; ++d) x[d] = p[d] + tau * (q[d] - p[d]);
            if (!allowed(x)) return true;
        }
        return false;
    };
    const auto test_dir = [&](const std::array<uint32_t, 3>& e_of,
                              const std::array<uint32_t, 3>& tri) -> bool {
        for (int k = 0; k < 3; ++k) {
            const uint32_t ip = e_of[k], iq = e_of[(k + 1) % 3];
            const int tp = in_tri_v(tri, ip), tq = in_tri_v(tri, iq);
            if (tp >= 0 && tq >= 0) continue;
            if (tp >= 0 || tq >= 0) {
                const int idx = tp >= 0 ? tp : tq;
                const uint32_t other = tp >= 0 ? iq : ip;
                const uint32_t va = tri[idx], vb = tri[(idx + 1) % 3], vc = tri[(idx + 2) % 3];
                const auto wedge_reject = [](const CertDP& da,
                                             const CertDP& db,
                                             const CertDP& dc,
                                             const CertDP& dq,
                                             const double eb) {
                    if (cert_orient3_d(da, db, dc, dq, eb) != 0) return true;
                    const int drop = cert_best_drop_d(da, db, dc);
                    const auto Ad = cert_proj_d(da, drop), Bd = cert_proj_d(db, drop),
                               Cd = cert_proj_d(dc, drop);
                    const auto Qd = cert_proj_d(dq, drop);
                    const int od = cert_orient2_d(Ad, Bd, Cd, eb);
                    return od != 0 &&
                           (cert_orient2_d(Ad, Bd, Qd, eb) == -od ||
                            cert_orient2_d(Cd, Ad, Qd, eb) == -od);
                };
                if (wedge_reject(d_at(va), d_at(vb), d_at(vc), d_at(other), err)) continue;
                if (d1_opt && d2_opt && e2_opt) {
                    const uint32_t ids[3] = {vb, vc, other};
                    CertDP sr_dd[3];
                    double err_dd = 0.0;
                    if (cert_scale_dd_vecs(sr_dd, *d1_opt, *d2_opt, *e2_opt, va, ids, 3, err_dd)) {
                        const CertDP zero = {{0.0, 0.0, 0.0}};
                        if (wedge_reject(zero, sr_dd[0], sr_dd[1], sr_dd[2], err_dd)) continue;
                    }
                }
                const QPoint rel[3] = {
                    qsub(x_at(vb), x_at(va)),
                    qsub(x_at(vc), x_at(va)),
                    qsub(x_at(other), x_at(va))};
                CertDP sr[3];
                double err_sr = 0.0;
                if (cert_scale_rel_vecs(sr, rel, 3, err_sr)) {
                    const CertDP zero = {{0.0, 0.0, 0.0}};
                    if (wedge_reject(zero, sr[0], sr[1], sr[2], err_sr)) continue;
                }
            }
            if (seg_tri(ip, iq, tri[0], tri[1], tri[2])) return true;
        }
        return false;
    };
    return test_dir(s, t) || test_dir(t, s);
}

struct CertBvh
{
    struct Node
    {
        CertDP lo, hi;
        uint32_t begin = 0, end = 0;
        int left = -1, right = -1;
    };
    std::vector<uint32_t> ids;
    std::vector<Node> nodes;
    int root = -1;

    static bool overlap(const CertDP& al, const CertDP& ah, const CertDP& bl, const CertDP& bh)
    {
        return ah[0] >= bl[0] && bh[0] >= al[0] && ah[1] >= bl[1] && bh[1] >= al[1] &&
               ah[2] >= bl[2] && bh[2] >= al[2];
    }

    void build(const std::vector<std::pair<CertDP, CertDP>>& B)
    {
        ids.clear();
        nodes.clear();
        root = -1;
        if (B.empty()) return;
        ids.resize(B.size());
        std::vector<CertDP> cent(B.size());
        for (uint32_t i = 0; i < uint32_t(B.size()); ++i) {
            ids[i] = i;
            for (int d = 0; d < 3; ++d) cent[i][d] = 0.5 * (B[i].first[d] + B[i].second[d]);
        }
        nodes.reserve(2 * (B.size() / 16 + 4));
        const auto rec = [&](auto&& self, const uint32_t b, const uint32_t e) -> int {
            const int idx = int(nodes.size());
            nodes.push_back(Node{});
            CertDP lo = B[ids[b]].first, hi = B[ids[b]].second;
            CertDP clo = cent[ids[b]], chi = clo;
            for (uint32_t k = b + 1; k < e; ++k) {
                const uint32_t id = ids[k];
                for (int d = 0; d < 3; ++d) {
                    lo[d] = std::min(lo[d], B[id].first[d]);
                    hi[d] = std::max(hi[d], B[id].second[d]);
                    clo[d] = std::min(clo[d], cent[id][d]);
                    chi[d] = std::max(chi[d], cent[id][d]);
                }
            }
            nodes[idx].lo = lo;
            nodes[idx].hi = hi;
            nodes[idx].begin = b;
            nodes[idx].end = e;
            if (e - b <= 16) return idx;
            int axis = 0;
            for (int d = 1; d < 3; ++d) {
                if (chi[d] - clo[d] > chi[axis] - clo[axis]) axis = d;
            }
            const uint32_t mid = b + (e - b) / 2;
            if (chi[axis] > clo[axis]) {
                std::nth_element(
                    ids.begin() + b,
                    ids.begin() + mid,
                    ids.begin() + e,
                    [&](const uint32_t x, const uint32_t y) {
                        return cent[x][axis] < cent[y][axis];
                    });
            }
            const int L = self(self, b, mid);
            const int R = self(self, mid, e);
            nodes[idx].left = L;
            nodes[idx].right = R;
            return idx;
        };
        root = rec(rec, 0, uint32_t(B.size()));
    }

    template <typename Visit>
    void self_pairs(const std::vector<std::pair<CertDP, CertDP>>& B, Visit&& visit) const
    {
        if (root < 0 || B.size() < 2) return;
        const auto cross_walk = [&](auto&& self, const int u, const int v) -> void {
            const Node& nu = nodes[u];
            const Node& nv = nodes[v];
            if (!overlap(nu.lo, nu.hi, nv.lo, nv.hi)) return;
            if (nu.left < 0 && nv.left < 0) {
                for (uint32_t x = nu.begin; x < nu.end; ++x) {
                    const uint32_t ix = ids[x];
                    const auto& bx = B[ix];
                    for (uint32_t y = nv.begin; y < nv.end; ++y) {
                        const uint32_t iy = ids[y];
                        const auto& by = B[iy];
                        if (overlap(bx.first, bx.second, by.first, by.second)) {
                            visit(std::min(ix, iy), std::max(ix, iy));
                        }
                    }
                }
                return;
            }
            if (nu.left >= 0 && (nv.left < 0 || (nu.end - nu.begin) >= (nv.end - nv.begin))) {
                self(self, nu.left, v);
                self(self, nu.right, v);
            } else {
                self(self, u, nv.left);
                self(self, u, nv.right);
            }
        };
        const auto self_walk = [&](auto&& self, const int u) -> void {
            const Node& nu = nodes[u];
            if (nu.left < 0) {
                for (uint32_t x = nu.begin; x < nu.end; ++x) {
                    const uint32_t ix = ids[x];
                    const auto& bx = B[ix];
                    for (uint32_t y = x + 1; y < nu.end; ++y) {
                        const uint32_t iy = ids[y];
                        const auto& by = B[iy];
                        if (overlap(bx.first, bx.second, by.first, by.second)) {
                            visit(std::min(ix, iy), std::max(ix, iy));
                        }
                    }
                }
                return;
            }
            self(self, nu.left);
            self(self, nu.right);
            cross_walk(cross_walk, nu.left, nu.right);
        };
        self_walk(self_walk, root);
    }

    template <typename Visit>
    void query(
        const std::vector<std::pair<CertDP, CertDP>>& B,
        const CertDP& ql,
        const CertDP& qh,
        Visit&& visit) const
    {
        if (root < 0) return;
        const auto walk = [&](auto&& self, const int u) -> bool {
            const Node& nu = nodes[u];
            if (!overlap(nu.lo, nu.hi, ql, qh)) return true;
            if (nu.left < 0) {
                for (uint32_t x = nu.begin; x < nu.end; ++x) {
                    const uint32_t ix = ids[x];
                    if (overlap(B[ix].first, B[ix].second, ql, qh)) {
                        if (!visit(ix)) return false;
                    }
                }
                return true;
            }
            return self(self, nu.left) && self(self, nu.right);
        };
        walk(walk, root);
    }
};

} // namespace

VolumeSurfaceMesh VolumeMap::surfaces_to_output(const VolumeSurfaceMesh& s, VolumeSurfaceStats* stats) const
{
    return map_surfaces(s, true, stats);
}

VolumeSurfaceMesh VolumeMap::surfaces_to_input(const VolumeSurfaceMesh& s, VolumeSurfaceStats* stats) const
{
    return map_surfaces(s, false, stats);
}

VolumeSurfaceMesh
VolumeMap::map_surfaces(const VolumeSurfaceMesh& in, const bool forward, VolumeSurfaceStats* stats_out) const
{
    const auto t_start = std::chrono::steady_clock::now();
    VolumeSurfaceStats st;
    st.vertices_in = in.vertices.size();
    st.triangles_in = in.triangles.size();
    std::vector<ExactPoint> pos;
    std::vector<Eigen::Vector3d> pos_d;
    pos.reserve(in.vertices.size());
    pos_d.reserve(in.vertices.size());
    std::vector<uint32_t> in_rep(in.vertices.size(), 0);
    {
        std::unordered_map<QPoint, uint32_t, QPointHash, QPointEq> in_canon;
        in_canon.reserve(in.vertices.size());
        for (size_t i = 0; i < in.vertices.size(); ++i) {
            ExactPoint x = exact_of(in.vertices[i]);
            const auto [it, fresh] = in_canon.emplace(x, uint32_t(pos.size()));
            if (fresh) {
                pos_d.push_back(to_d(x));
                pos.push_back(std::move(x));
            }
            in_rep[i] = it->second;
        }
    }
    std::vector<uint32_t> pos_ver(pos.size(), 1);
    struct NonCopEntry
    {
        std::array<uint32_t, 4> idx = {{0, 0, 0, 0}};
        std::array<uint32_t, 4> ver = {{0, 0, 0, 0}};
    };
    constexpr size_t kNonCopMask = (size_t(1) << 18) - 1;
    std::vector<NonCopEntry> non_cop_cache(kNonCopMask + 1);
    const auto is_non_coplanar_4 = [&](const uint32_t a0,
                                       const uint32_t a1,
                                       const uint32_t a2,
                                       const uint32_t x) {
        const size_t h = (size_t(a0) * 2654435761ULL ^ size_t(a1) * 2246822519ULL ^
                          size_t(a2) * 3266489917ULL ^ size_t(x) * 668265263ULL) &
                         kNonCopMask;
        NonCopEntry& ce = non_cop_cache[h];
        const std::array<uint32_t, 4> qi = {{a0, a1, a2, x}};
        const std::array<uint32_t, 4> qv = {{pos_ver[a0], pos_ver[a1], pos_ver[a2], pos_ver[x]}};
        if (ce.idx == qi && ce.ver == qv) return true;
        if (exact_det_sign(pos[a0], pos[a1], pos[a2], pos[x]) != 0) {
            ce.idx = qi;
            ce.ver = qv;
            return true;
        }
        return false;
    };
    struct Poly
    {
        std::vector<uint32_t> v;
        uint32_t sheet = 0, region = VolumePoint::kAnyRegion;
        uint64_t affine_tag = 0;
        bool alive = true;
        Eigen::Vector3d lo, hi;
    };
    std::vector<Poly> polys;
    // a grid over the operations' boxes, as map() finds points with
    Eigen::Vector3d surf_lo = m_grid_lo, surf_hi = m_grid_hi;
    for (const auto& vp : in.vertices) {
        if (vp.position.allFinite()) {
            surf_lo = surf_lo.cwiseMin(vp.position);
            surf_hi = surf_hi.cwiseMax(vp.position);
        }
    }
    const Eigen::Vector3d surf_span = (surf_hi - surf_lo).cwiseMax(1.0);
    surf_lo -= 2.0 * surf_span;
    surf_hi += 2.0 * surf_span;
    const double h = std::max(
        {m_grid_cell / 4.0, (m_grid_hi - m_grid_lo).maxCoeff() / 256.0, 1e-300});
    const auto key = [&](const Eigen::Vector3d& x) {
        std::array<int64_t, 3> k;
        for (int d = 0; d < 3; ++d) k[d] = int64_t(std::floor((x[d] - m_grid_lo[d]) / h));
        return k;
    };
    struct KeyHash
    {
        size_t operator()(const std::array<int64_t, 3>& k) const
        {
            return size_t(k[0] * 73856093) ^ size_t(k[1] * 19349663) ^ size_t(k[2] * 83492791);
        }
    };
    std::unordered_map<std::array<int64_t, 3>, std::vector<uint32_t>, KeyHash> grid;
    const auto k_lo = key(surf_lo), k_hi = key(surf_hi);
    const auto insert = [&](const uint32_t id) {
        Poly& P = polys[id];
        P.lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
        P.hi = -P.lo;
        for (const uint32_t v : P.v) {
            const Eigen::Vector3d& d = pos_d[v];
            P.lo = P.lo.cwiseMin(d);
            P.hi = P.hi.cwiseMax(d);
        }
        auto a = key(P.lo), b = key(P.hi);
        for (int d = 0; d < 3; ++d) {
            a[d] = std::max(a[d], k_lo[d]);
            b[d] = std::min(b[d], k_hi[d]);
        }
        for (int64_t x = a[0]; x <= b[0]; ++x) {
            for (int64_t y = a[1]; y <= b[1]; ++y) {
                for (int64_t z = a[2]; z <= b[2]; ++z) grid[{{x, y, z}}].push_back(id);
            }
        }
    };
    uint64_t next_affine_tag = 1;
    for (const auto& t : in.triangles) {
        const uint32_t a = in_rep[t.v[0]], b = in_rep[t.v[1]], c = in_rep[t.v[2]];
        if (a == b || b == c || c == a || collinear(pos[a], pos[b], pos[c])) continue;
        Poly P;
        P.v = {a, b, c};
        P.sheet = t.sheet;
        P.region = t.region;
        P.affine_tag = next_affine_tag++;
        polys.push_back(std::move(P));
        insert(uint32_t(polys.size() - 1));
    }
    const size_t n_edits = m_volume.edits.size();
    size_t alive_polys = polys.size();
    std::vector<uint32_t> seen_stamp;
    uint32_t cur_stamp = 0;
    const auto next_stamp = [&]() {
        if (++cur_stamp == 0) {
            std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
            cur_stamp = 1;
        }
        if (seen_stamp.size() < polys.size()) seen_stamp.resize(polys.size(), 0);
    };
    for (size_t step = 0; step < n_edits; ++step) {
        const size_t k = forward ? step : n_edits - 1 - step;
        if (step % 1000 == 0 && step > 0) {
            alive_polys = 0;
            for (const Poly& P : polys) alive_polys += P.alive;
            logger().info(
                "surfaces: operation {} of {}, {} polygons, {} vertices, {:.1f}s",
                step,
                n_edits,
                alive_polys,
                pos.size(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        }
        const auto& [blo, bhi] = m_boxes[k];
        // the polygons whose box meets the operation's
        // grid lookups padded past boxes_meet's own pad, so a point a rounding off a cell's side
        // still finds the polygons registered in the cell next to it
        const auto grid_pad = [](const Eigen::Vector3d& x) {
            return Eigen::Vector3d::Constant(std::max(1.0, x.cwiseAbs().maxCoeff()) * 0x1p-38);
        };
        std::vector<uint32_t> cand;
        {
            next_stamp();
            auto a = key(blo - grid_pad(blo)), b = key(bhi + grid_pad(bhi));
            for (int d = 0; d < 3; ++d) {
                a[d] = std::max(a[d], k_lo[d]);
                b[d] = std::min(b[d], k_hi[d]);
            }
            for (int64_t x = a[0]; x <= b[0]; ++x) {
                for (int64_t y = a[1]; y <= b[1]; ++y) {
                    for (int64_t z = a[2]; z <= b[2]; ++z) {
                        const auto it = grid.find({{x, y, z}});
                        if (it == grid.end()) continue;
                        auto& bucket = it->second;
                        size_t dead = 0;
                        for (const uint32_t id : bucket) dead += !polys[id].alive;
                        if (2 * dead > bucket.size()) {
                            bucket.erase(
                                std::remove_if(
                                    bucket.begin(),
                                    bucket.end(),
                                    [&](const uint32_t id) { return !polys[id].alive; }),
                                bucket.end());
                        }
                        for (const uint32_t id : bucket) {
                            if (!polys[id].alive || seen_stamp[id] == cur_stamp) continue;
                            seen_stamp[id] = cur_stamp;
                            if (!boxes_meet({polys[id].lo, polys[id].hi}, {blo, bhi})) continue;
                            cand.push_back(id);
                        }
                    }
                }
            }
        }
        if (cand.empty()) continue;
        const auto& e = m_volume.edits[k];
        std::vector<uint32_t> regions_after;
        const Tets tets_after = e.tets_after(&regions_after);
        const EditGeometry geo(e);
        const int s1 = forward ? 0 : 1, s2 = 1 - s1;
        const Tets& T1 = forward ? e.tets : tets_after;
        const std::vector<uint32_t>& R1 = forward ? e.regions : regions_after;
        const Tets& T2 = forward ? tets_after : e.tets;
        const std::vector<uint32_t>& R2 = forward ? regions_after : e.regions;
        if (T1.empty()) continue;

        std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> tbox(T1.size());
        for (size_t q = 0; q < T1.size(); ++q) {
            std::vector<PieceVertex> c;
            c.reserve(4);
            for (const Vid v : T1[q]) c.push_back(PieceVertex{0, QBary{}, geo.Xq[s1][v]});
            tbox[q] = box_of(c);
        }
        bool any_box = false;
        for (const uint32_t pid : cand) {
            const std::pair<Eigen::Vector3d, Eigen::Vector3d> pbox{polys[pid].lo, polys[pid].hi};
            for (size_t q = 0; q < T1.size(); ++q) {
                if (boxes_meet(pbox, tbox[q])) {
                    any_box = true;
                    break;
                }
            }
            if (any_box) break;
        }
        if (!any_box) continue;

        const auto om = op(k);
        if (!om) {
            ++st.ops_failed;
            continue;
        }
        std::map<Tet, uint32_t> region_after;
        for (size_t t = 0; t < T2.size(); ++t) region_after[sorted(T2[t])] = R2[t];

        bool multi_region = false;
        for (size_t q = 1; q < R1.size(); ++q) {
            if (R1[q] != R1[0]) {
                multi_region = true;
                break;
            }
        }
        PieceContext ctx;
        ctx.next_id = uint32_t(pos.size());
        for (const uint32_t pid : cand) {
            for (const uint32_t v : polys[pid].v) ctx.seed(&e, 0, pos[v], v);
        }
        const auto name0 = [&](const PieceVertex& v) { return ctx.id_of(&e, 0, v.x); };
        const auto no_name = [](const PieceVertex&) { return uint32_t(0); };
        struct Rest
        {
            uint32_t poly;
            std::vector<std::vector<PieceVertex>> parts;
        };
        struct DirectPiece
        {
            std::vector<uint32_t> ids;
            uint32_t sheet = 0, region = 0;
            uint64_t affine_tag = 0;
        };
        std::map<std::pair<uint64_t, size_t>, uint64_t> cone_tag;
        const auto get_cone_tag = [&](const uint64_t base_tag, const size_t ci) {
            const auto [it, fresh] = cone_tag.emplace(std::make_pair(base_tag, ci), next_affine_tag);
            if (fresh) ++next_affine_tag;
            return it->second;
        };
        std::vector<Piece> pieces;
        std::vector<DirectPiece> direct_pieces;
        std::vector<Rest> rests;
        std::unordered_map<uint32_t, ExactPoint> fpos;
        std::unordered_map<uint32_t, std::pair<Tet, QBary>> where;

        // Direct cone partitioning: when every pair of the operation is a real radial pair on the
        // history's own exact positions (with disjoint patch domains), the radial map is affine on
        // each boundary-cell cone (s1, P0, P1, P2) -> (s2, Y0, Y1, Y2) and the exact identity on
        // every fixed face cone with s1 == s2 and stationary corners -- completely independent of
        // S1's and S2's internal mesh tetrahedra. Partitioning polygons directly against only the
        // non-identity 3D cones avoids slicing across S1 and S2 mesh tets.
        struct ConeTet
        {
            std::array<QPoint, 4> c;
            std::array<QPoint, 4> img;
            QTetFrame frame;
            uint32_t reg = 0;
            std::pair<Eigen::Vector3d, Eigen::Vector3d> box;
        };
        struct WholeCone
        {
            std::array<QPoint, 4> c;
            std::pair<Eigen::Vector3d, Eigen::Vector3d> box;
        };
        std::vector<ConeTet> cone_tets;
        std::vector<WholeCone> whole_cones;
        Eigen::Vector3d cones_lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
        Eigen::Vector3d cones_hi = -cones_lo;
        bool direct_radial = om->rename.empty() && !om->pairs.empty();
        if (direct_radial) {
            std::map<Tet, uint32_t> region_before;
            for (size_t q = 0; q < T1.size(); ++q) region_before[sorted(T1[q])] = R1[q];
            for (size_t q = 0; q < T1.size() && direct_radial; ++q) {
                int n_has = 0;
                for (const auto& pr : om->pairs) n_has += pr->has(T1[q], forward);
                if (n_has > 1) {
                    direct_radial = false;
                    break;
                }
                if (n_has == 0) {
                    for (const Vid v : T1[q]) {
                        if (!geo.stays(v)) direct_radial = false;
                    }
                    const auto it_a = region_after.find(sorted(T1[q]));
                    if (it_a == region_after.end() || it_a->second != R1[q]) direct_radial = false;
                }
            }
            const auto qpoint_less = [](const QPoint& a, const QPoint& b) {
                if (!(a[0] == b[0])) return a[0] < b[0];
                if (!(a[1] == b[1])) return a[1] < b[1];
                return a[2] < b[2];
            };
            for (const auto& pr : om->pairs) {
                if (!direct_radial) break;
                const auto* rp = dynamic_cast<const RadialPair*>(pr.get());
                if (!rp || !rp->real) {
                    direct_radial = false;
                    break;
                }
                const StarPatch& S1 = forward ? *rp->Sb : *rp->Sa;
                const StarPatch& S2 = forward ? *rp->Sa : *rp->Sb;
                if (S1.tets().empty() || S2.tets().empty()) {
                    direct_radial = false;
                    break;
                }
                std::optional<uint32_t> pair_reg;
                for (const Tet& t : S1.tets()) {
                    const auto it_b = region_before.find(sorted(t));
                    if (it_b == region_before.end()) {
                        direct_radial = false;
                        break;
                    }
                    if (!pair_reg) {
                        pair_reg = it_b->second;
                    } else if (*pair_reg != it_b->second) {
                        direct_radial = false;
                        break;
                    }
                    for (const Vid v : t) {
                        if (v >= geo.Xq[s1].size() || !QPointEq()(S1.exact(v), geo.Xq[s1][v])) {
                            direct_radial = false;
                            break;
                        }
                    }
                    if (!direct_radial) break;
                }
                if (!direct_radial || !pair_reg) {
                    direct_radial = false;
                    break;
                }
                for (const Tet& t2 : S2.tets()) {
                    const auto it_a = region_after.find(sorted(t2));
                    if (it_a == region_after.end() || it_a->second != *pair_reg) {
                        direct_radial = false;
                        break;
                    }
                    for (const Vid v : t2) {
                        if (v >= geo.Xq[s2].size() || !QPointEq()(S2.exact(v), geo.Xq[s2][v])) {
                            direct_radial = false;
                            break;
                        }
                    }
                    if (!direct_radial) break;
                }
                if (!direct_radial) break;

                const QPoint& s1_c = S1.exact_centre();
                const QPoint& s2_c = S2.exact_centre();
                const bool same_c = QPointEq()(s1_c, s2_c);
                for (const Tri& f : S1.faces()) {
                    if (!direct_radial) break;
                    const bool is_fixed = rp->fixed.count(f) > 0;
                    if (!is_fixed && !rp->cap.q) {
                        direct_radial = false;
                        break;
                    }
                    if (is_fixed && same_c &&
                        QPointEq()(S1.exact(f[0]), S2.exact(f[0])) &&
                        QPointEq()(S1.exact(f[1]), S2.exact(f[1])) &&
                        QPointEq()(S1.exact(f[2]), S2.exact(f[2]))) {
                        continue;
                    }
                    const std::array<QPoint, 3> f1_q = {
                        {S1.exact(f[0]), S1.exact(f[1]), S1.exact(f[2])}};
                    const std::array<const QPoint*, 3> f1_p = {{&f1_q[0], &f1_q[1], &f1_q[2]}};
                    std::array<QPoint, 3> f2_q;
                    std::array<const QPoint*, 3> f2_p;
                    if (is_fixed) {
                        f2_q = {{S2.exact(f[0]), S2.exact(f[1]), S2.exact(f[2])}};
                        f2_p = {{&f2_q[0], &f2_q[1], &f2_q[2]}};
                    }
                    const auto eval_face = [&](const QW& w) -> QPoint {
                        if (is_fixed) return q_combine(w, f2_p);
                        const auto [g, w2] = rp->cap.q(f, w, forward);
                        std::array<QPoint, 3> qc;
                        std::array<const QPoint*, 3> qp;
                        QW qw;
                        for (int k2 = 0; k2 < 3; ++k2) {
                            qc[k2] = S2.exact(g[k2]);
                            qp[k2] = &qc[k2];
                            qw[k2] = w2[k2].get_sign() < 0 ? Rat(0.) : w2[k2];
                        }
                        return q_combine(qw, qp);
                    };
                    const size_t first_ci = cone_tets.size();
                    std::vector<std::vector<QW>> polys_2d;
                    try {
                        if (!is_fixed && rp->cap.cells) {
                            polys_2d = rp->cap.cells(f, forward);
                        } else {
                            polys_2d.push_back({
                                QW{{Rat(1.), Rat(0.), Rat(0.)}},
                                QW{{Rat(0.), Rat(1.), Rat(0.)}},
                                QW{{Rat(0.), Rat(0.), Rat(1.)}}});
                        }
                        for (const auto& poly2 : polys_2d) {
                            std::vector<QW> clean_w;
                            std::vector<QPoint> P_vec, Y_vec;
                            clean_w.reserve(poly2.size());
                            P_vec.reserve(poly2.size());
                            Y_vec.reserve(poly2.size());
                            for (size_t m = 0; m < poly2.size(); ++m) {
                                const QPoint Pm = q_combine(poly2[m], f1_p);
                                if (!P_vec.empty() && QPointEq()(P_vec.back(), Pm)) continue;
                                P_vec.push_back(Pm);
                                Y_vec.push_back(eval_face(poly2[m]));
                                clean_w.push_back(poly2[m]);
                            }
                            while (P_vec.size() > 1 && QPointEq()(P_vec.front(), P_vec.back())) {
                                P_vec.pop_back();
                                Y_vec.pop_back();
                                clean_w.pop_back();
                            }
                            if (P_vec.size() < 3) continue;
                            std::vector<std::array<uint32_t, 3>> tris;
                            if (P_vec.size() == 3) {
                                if (!collinear(P_vec[0], P_vec[1], P_vec[2])) {
                                    tris.push_back({{0, 1, 2}});
                                }
                            } else {
                                std::vector<uint32_t> order(P_vec.size());
                                for (size_t m = 0; m < P_vec.size(); ++m) order[m] = uint32_t(m);
                                std::sort(
                                    order.begin(),
                                    order.end(),
                                    [&](uint32_t a, uint32_t b) {
                                        return qpoint_less(P_vec[a], P_vec[b]);
                                    });
                                std::vector<uint32_t> rank_of(P_vec.size());
                                std::vector<QPoint> rank_pos(P_vec.size());
                                for (size_t r = 0; r < P_vec.size(); ++r) {
                                    rank_of[order[r]] = uint32_t(r);
                                    rank_pos[r] = P_vec[order[r]];
                                }
                                std::vector<uint32_t> loop(P_vec.size());
                                for (size_t m = 0; m < P_vec.size(); ++m) loop[m] = rank_of[m];
                                for (const auto& t2 : triangulate_convex(std::move(loop), rank_pos)) {
                                    tris.push_back({{order[t2[0]], order[t2[1]], order[t2[2]]}});
                                }
                            }
                            const Rat third = Rat(1.) / Rat(3.);
                            for (const auto& tri : tris) {
                                if (!is_fixed) {
                                    QW w_mid;
                                    for (int c2 = 0; c2 < 3; ++c2) {
                                        w_mid[c2] = (clean_w[tri[0]][c2] + clean_w[tri[1]][c2] +
                                                     clean_w[tri[2]][c2]) *
                                                    third;
                                    }
                                    const QPoint Y_mid = eval_face(w_mid);
                                    QPoint Y_avg;
                                    for (int d = 0; d < 3; ++d) {
                                        Y_avg[d] = (Y_vec[tri[0]][d] + Y_vec[tri[1]][d] +
                                                    Y_vec[tri[2]][d]) *
                                                   third;
                                    }
                                    if (!QPointEq()(Y_mid, Y_avg)) {
                                        direct_radial = false;
                                        break;
                                    }
                                }
                                ConeTet ct;
                                ct.c = {{s1_c, P_vec[tri[0]], P_vec[tri[1]], P_vec[tri[2]]}};
                                ct.img = {{s2_c, Y_vec[tri[0]], Y_vec[tri[1]], Y_vec[tri[2]]}};
                                ct.frame = q_frame(ct.c[0], ct.c[1], ct.c[2], ct.c[3]);
                                if (ct.frame.flat ||
                                    exact_det_sign(
                                        ct.img[0], ct.img[1], ct.img[2], ct.img[3]) == 0) {
                                    direct_radial = false;
                                    break;
                                }
                                ct.reg = *pair_reg;
                                std::vector<PieceVertex> cv;
                                cv.reserve(4);
                                for (const auto& x : ct.c) cv.push_back(PieceVertex{0, QBary{}, x});
                                ct.box = box_of(cv);
                                cones_lo = cones_lo.cwiseMin(ct.box.first);
                                cones_hi = cones_hi.cwiseMax(ct.box.second);
                                cone_tets.push_back(std::move(ct));
                            }
                            if (!direct_radial) break;
                        }
                        if (direct_radial && cone_tets.size() > first_ci) {
                            const Rat full_abs = abs(qdet(s1_c, f1_q[0], f1_q[1], f1_q[2]));
                            Rat sum_abs(0.);
                            for (size_t ci = first_ci; ci < cone_tets.size(); ++ci) {
                                sum_abs = sum_abs + abs(qdet(
                                                        cone_tets[ci].c[0],
                                                        cone_tets[ci].c[1],
                                                        cone_tets[ci].c[2],
                                                        cone_tets[ci].c[3]));
                            }
                            if (sum_abs == full_abs) {
                                WholeCone wc;
                                wc.c = {{s1_c, f1_q[0], f1_q[1], f1_q[2]}};
                                std::vector<PieceVertex> wv = {
                                    PieceVertex{0, QBary{}, wc.c[0]},
                                    PieceVertex{0, QBary{}, wc.c[1]},
                                    PieceVertex{0, QBary{}, wc.c[2]},
                                    PieceVertex{0, QBary{}, wc.c[3]}};
                                wc.box = box_of(wv);
                                whole_cones.push_back(std::move(wc));
                            } else {
                                for (size_t ci = first_ci; ci < cone_tets.size(); ++ci) {
                                    whole_cones.push_back(
                                        WholeCone{cone_tets[ci].c, cone_tets[ci].box});
                                }
                            }
                        }
                    } catch (const Fail&) {
                        direct_radial = false;
                        break;
                    }
                }
            }
        }

        if (direct_radial) {
            if (cone_tets.empty()) continue;

            // Build a single-pass star-shaped BoundaryFrustum exterior partition of the union of
            // `whole_cones` (cancelling both internal cap-cell splits and shared surface/link
            // walls), so `rem` never slices exterior polygons by internal cone planes.
            struct ConeFrustum
            {
                std::array<uint32_t, 3> f;
                int out_sgn = 0;
                std::array<int, 3> cone_sg = {{0, 0, 0}};
                std::pair<Eigen::Vector3d, Eigen::Vector3d> f_box;
            };
            std::vector<QPoint> wv_pos;
            std::unordered_map<QPoint, uint32_t, QPointHash, QPointEq> wv_id;
            const auto get_wvid = [&](const QPoint& x) {
                const auto [it, fresh] = wv_id.emplace(x, uint32_t(wv_pos.size()));
                if (fresh) wv_pos.push_back(x);
                return it->second;
            };
            struct WFaceRec
            {
                std::array<uint32_t, 3> f;
                uint32_t opp = 0;
                int count = 0;
            };
            std::map<std::array<uint32_t, 3>, WFaceRec> wfmap;
            for (const WholeCone& wc : whole_cones) {
                const std::array<uint32_t, 4> wt = {
                    {get_wvid(wc.c[0]), get_wvid(wc.c[1]), get_wvid(wc.c[2]), get_wvid(wc.c[3])}};
                for (int c = 0; c < 4; ++c) {
                    std::array<uint32_t, 3> f = {
                        {wt[(c + 1) % 4], wt[(c + 2) % 4], wt[(c + 3) % 4]}};
                    std::sort(f.begin(), f.end());
                    auto& rec = wfmap[f];
                    rec.f = f;
                    rec.opp = wt[c];
                    ++rec.count;
                }
            }
            std::vector<std::pair<std::array<uint32_t, 3>, int>> wbfaces;
            std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> wedge_faces;
            std::set<uint32_t> wbverts;
            for (const auto& [f, rec] : wfmap) {
                if (rec.count != 1) continue;
                const int in_s = exact_det_sign(
                    wv_pos[f[0]], wv_pos[f[1]], wv_pos[f[2]], wv_pos[rec.opp]);
                if (in_s == 0) {
                    wbfaces.clear();
                    break;
                }
                const size_t idx = wbfaces.size();
                wbfaces.emplace_back(f, -in_s);
                for (int e_i = 0; e_i < 3; ++e_i) {
                    uint32_t u = f[e_i], v = f[(e_i + 1) % 3];
                    if (u > v) std::swap(u, v);
                    wedge_faces[{u, v}].push_back(idx);
                    wbverts.insert(f[e_i]);
                }
            }
            bool wclosed = !wbfaces.empty();
            for (const auto& [edge, inc] : wedge_faces) {
                if (inc.size() != 2) {
                    wclosed = false;
                    break;
                }
            }
            if (wclosed) {
                std::vector<char> vis(wbfaces.size(), 0);
                std::vector<size_t> st_bfs = {0};
                vis[0] = 1;
                size_t reached = 0;
                while (!st_bfs.empty()) {
                    const size_t u = st_bfs.back();
                    st_bfs.pop_back();
                    ++reached;
                    const auto& f = wbfaces[u].first;
                    for (int e_i = 0; e_i < 3; ++e_i) {
                        uint32_t a = f[e_i], b = f[(e_i + 1) % 3];
                        if (a > b) std::swap(a, b);
                        for (const size_t nb : wedge_faces[{a, b}]) {
                            if (!vis[nb]) {
                                vis[nb] = 1;
                                st_bfs.push_back(nb);
                            }
                        }
                    }
                }
                if (reached != wbfaces.size()) wclosed = false;
            }
            bool cone_star = false;
            QPoint cone_centre;
            Eigen::Vector3d cone_centre_d = Eigen::Vector3d::Zero();
            std::vector<ConeFrustum> cone_frustums;
            if (wclosed) {
                std::vector<QPoint> cands;
                for (const Vid v : e.op_vertices) {
                    if (v < geo.Xq[s1].size()) cands.push_back(geo.Xq[s1][v]);
                }
                if (e.op_vertices.size() >= 2 && e.op_vertices[0] < geo.Xq[s1].size() &&
                    e.op_vertices[1] < geo.Xq[s1].size()) {
                    QPoint mid;
                    for (int d = 0; d < 3; ++d) {
                        mid[d] = (geo.Xq[s1][e.op_vertices[0]][d] +
                                  geo.Xq[s1][e.op_vertices[1]][d]) *
                                 Rat(0.5);
                    }
                    cands.push_back(std::move(mid));
                }
                for (const auto& pr : om->pairs) {
                    const auto* rp = static_cast<const RadialPair*>(pr.get());
                    const QPoint& sc = (forward ? rp->Sb : rp->Sa)->exact_centre();
                    cands.push_back(sc);
                    for (const Vid v : e.op_vertices) {
                        if (v < geo.Xq[s1].size()) {
                            QPoint mid;
                            for (int d = 0; d < 3; ++d) {
                                mid[d] = (sc[d] + geo.Xq[s1][v][d]) * Rat(0.5);
                            }
                            cands.push_back(std::move(mid));
                        }
                    }
                }
                if (!wbverts.empty()) {
                    QPoint avg = {{Rat(0.), Rat(0.), Rat(0.)}};
                    for (const uint32_t v : wbverts) {
                        for (int d = 0; d < 3; ++d) avg[d] = avg[d] + wv_pos[v][d];
                    }
                    const Rat inv(1.0 / double(wbverts.size()));
                    for (int d = 0; d < 3; ++d) avg[d] = avg[d] * inv;
                    cands.push_back(std::move(avg));
                }
                const Rat third = Rat(1.) / Rat(3.);
                for (const QPoint& o : cands) {
                    bool sees_all = true;
                    for (const auto& [f, out_sgn] : wbfaces) {
                        if (exact_det_sign(wv_pos[f[0]], wv_pos[f[1]], wv_pos[f[2]], o) !=
                            -out_sgn) {
                            sees_all = false;
                            break;
                        }
                    }
                    if (!sees_all) continue;
                    cone_star = true;
                    cone_centre = o;
                    cone_centre_d = to_d(o);
                    cone_frustums.reserve(wbfaces.size());
                    for (const auto& [f, out_sgn] : wbfaces) {
                        ConeFrustum bf;
                        bf.f = f;
                        bf.out_sgn = out_sgn;
                        QPoint fmid;
                        for (int d = 0; d < 3; ++d) {
                            fmid[d] =
                                (wv_pos[f[0]][d] + wv_pos[f[1]][d] + wv_pos[f[2]][d]) * third;
                        }
                        for (int e_i = 0; e_i < 3; ++e_i) {
                            bf.cone_sg[e_i] = exact_det_sign(
                                o, wv_pos[f[e_i]], wv_pos[f[(e_i + 1) % 3]], fmid);
                        }
                        std::vector<PieceVertex> fv = {
                            PieceVertex{0, QBary{}, wv_pos[f[0]]},
                            PieceVertex{0, QBary{}, wv_pos[f[1]]},
                            PieceVertex{0, QBary{}, wv_pos[f[2]]}};
                        bf.f_box = box_of(fv);
                        cone_frustums.push_back(std::move(bf));
                    }
                    break;
                }
            }

            const double cones_span = (cones_hi - cones_lo).maxCoeff();
            std::unordered_map<uint64_t, QBary> cone_bary;
            for (const uint32_t pid : cand) {
                const Poly& P = polys[pid];
                if (!boxes_meet({P.lo, P.hi}, {cones_lo, cones_hi})) continue;
                std::vector<PieceVertex> pv;
                pv.reserve(P.v.size());
                for (const uint32_t v : P.v) pv.push_back(PieceVertex{v, QBary{}, pos[v]});
                const auto pbox = box_of(pv);
                std::vector<size_t> hit_cones;
                Eigen::Vector3d hit_lo =
                    Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
                Eigen::Vector3d hit_hi = -hit_lo;
                for (size_t ci = 0; ci < cone_tets.size(); ++ci) {
                    const ConeTet& ct = cone_tets[ci];
                    if (!boxes_meet(pbox, ct.box)) continue;
                    const std::array<const QPoint*, 4> c = {
                        {&ct.c[0], &ct.c[1], &ct.c[2], &ct.c[3]}};
                    auto inside = clip_tet(pv, c, name0);
                    if (inside.empty()) continue;
                    const auto ibox = box_of(inside);
                    hit_lo = hit_lo.cwiseMin(ibox.first);
                    hit_hi = hit_hi.cwiseMax(ibox.second);
                    hit_cones.push_back(ci);
                    const std::array<const QPoint*, 4> ip = {
                        {&ct.img[0], &ct.img[1], &ct.img[2], &ct.img[3]}};
                    std::vector<uint32_t> ids;
                    ids.reserve(inside.size());
                    bool all_stayed = true;
                    for (const auto& v : inside) {
                        const uint64_t bkey = (uint64_t(v.id) << 20) ^ uint64_t(ci);
                        auto bit = cone_bary.find(bkey);
                        if (bit == cone_bary.end()) {
                            bit = cone_bary.emplace(bkey, q_barycentric(ct.frame, v.x)).first;
                        }
                        ExactPoint Y = q_combine(bit->second, ip);
                        if (all_stayed && !QPointEq()(Y, v.x)) all_stayed = false;
                        const auto it = fpos.find(v.id);
                        if (it == fpos.end()) {
                            fpos.emplace(v.id, std::move(Y));
                        } else if (!QPointEq()(it->second, Y)) {
                            ++st.inconsistent_vertices;
                        }
                        ids.push_back(v.id);
                    }
                    const uint64_t piece_tag =
                        all_stayed ? P.affine_tag : get_cone_tag(P.affine_tag, ci);
                    direct_pieces.push_back(
                        DirectPiece{std::move(ids), P.sheet, ct.reg, piece_tag});
                }
                if (hit_cones.empty()) continue;

                std::vector<std::vector<PieceVertex>> rem;
                std::vector<PieceVertex> core = pv;
                if ((pbox.second - pbox.first).maxCoeff() >
                    8.0 * std::max(cones_span, 1e-30)) {
                    const double scale = std::max(
                        {1.0, hit_lo.cwiseAbs().maxCoeff(), hit_hi.cwiseAbs().maxCoeff()});
                    const double peel_step = std::ldexp(
                        1.0,
                        int(std::floor(std::log2(std::max(cones_span * 0.5, scale * 1e-9)))));
                    for (int d = 0; d < 3 && !core.empty(); ++d) {
                        const double lo_cut = (std::floor(hit_lo[d] / peel_step) - 1.0) * peel_step;
                        const double hi_cut = (std::ceil(hit_hi[d] / peel_step) + 1.0) * peel_step;
                        const int u = (d + 1) % 3, w = (d + 2) % 3;
                        const auto make_axis_plane = [&](const double val) {
                            std::array<QPoint, 3> ax = {{
                                {{Rat(0.), Rat(0.), Rat(0.)}},
                                {{Rat(0.), Rat(0.), Rat(0.)}},
                                {{Rat(0.), Rat(0.), Rat(0.)}}}};
                            const Rat qv(val);
                            ax[0][d] = qv;
                            ax[1][d] = qv;
                            ax[1][u] = Rat(1.);
                            ax[2][d] = qv;
                            ax[2][w] = Rat(1.);
                            return ax;
                        };
                        if (pbox.first[d] < lo_cut) {
                            const auto axP = make_axis_plane(lo_cut);
                            auto out = clip_plane(core, axP[0], axP[1], axP[2], -1, name0);
                            if (!out.empty()) rem.push_back(std::move(out));
                            core = clip_plane(core, axP[0], axP[1], axP[2], 1, name0);
                        }
                        if (!core.empty() && pbox.second[d] > hi_cut) {
                            const auto axP = make_axis_plane(hi_cut);
                            auto out = clip_plane(core, axP[0], axP[1], axP[2], 1, name0);
                            if (!out.empty()) rem.push_back(std::move(out));
                            core = clip_plane(core, axP[0], axP[1], axP[2], -1, name0);
                        }
                    }
                }
                if (!core.empty()) {
                    if (cone_star) {
                        const auto cbox = box_of(core);
                        const std::pair<Eigen::Vector3d, Eigen::Vector3d> pyr_box{
                            cbox.first.cwiseMin(cone_centre_d),
                            cbox.second.cwiseMax(cone_centre_d)};
                        for (const ConeFrustum& bf : cone_frustums) {
                            if (!boxes_meet(bf.f_box, pyr_box)) continue;
                            auto sub = clip_plane(
                                core,
                                wv_pos[bf.f[0]],
                                wv_pos[bf.f[1]],
                                wv_pos[bf.f[2]],
                                bf.out_sgn,
                                name0);
                            for (int e_i = 0; e_i < 3 && !sub.empty(); ++e_i) {
                                if (bf.cone_sg[e_i] == 0) continue;
                                sub = clip_plane(
                                    sub,
                                    cone_centre,
                                    wv_pos[bf.f[e_i]],
                                    wv_pos[bf.f[(e_i + 1) % 3]],
                                    bf.cone_sg[e_i],
                                    name0);
                            }
                            if (!sub.empty()) rem.push_back(std::move(sub));
                        }
                    } else {
                        std::vector<std::vector<PieceVertex>> cur_rem = {std::move(core)};
                        for (const WholeCone& wc : whole_cones) {
                            if (!boxes_meet(pbox, wc.box)) continue;
                            const std::array<const QPoint*, 4> c = {
                                {&wc.c[0], &wc.c[1], &wc.c[2], &wc.c[3]}};
                            std::vector<std::vector<PieceVertex>> next;
                            for (auto& Q : cur_rem) {
                                if (!boxes_meet(box_of(Q), wc.box) ||
                                    clip_tet(Q, c, no_name).empty()) {
                                    next.push_back(std::move(Q));
                                    continue;
                                }
                                std::vector<PieceVertex> cur = Q;
                                for (int f = 0; f < 4 && !cur.empty(); ++f) {
                                    std::array<const QPoint*, 3> fc;
                                    int m = 0;
                                    for (int j = 0; j < 4; ++j) {
                                        if (j != f) fc[m++] = c[j];
                                    }
                                    const int sg = exact_det_sign(*fc[0], *fc[1], *fc[2], *c[f]);
                                    auto out = clip_plane(cur, *fc[0], *fc[1], *fc[2], -sg, name0);
                                    if (!out.empty()) next.push_back(std::move(out));
                                    cur = clip_plane(cur, *fc[0], *fc[1], *fc[2], sg, name0);
                                }
                            }
                            cur_rem = std::move(next);
                        }
                        for (auto& Q : cur_rem) rem.push_back(std::move(Q));
                    }
                }
                rests.push_back(Rest{pid, std::move(rem)});
            }
            if (rests.empty()) continue;
            st.pieces_mapped += direct_pieces.size();
            ++st.ops_touched;
        }
        std::unordered_map<uint32_t, ExactPoint> pre_pos;
        if (!direct_radial) {
            // Where the operation moves nothing: radial pairs on the history's own positions with
            // one centre are the identity on the cones over the faces they keep, at the same place
            // before and after. Then a polygon that meets none of the moving pieces -- the cones
            // over the other faces, and tets no pair maps whose corners move -- is left whole.
            struct Moving
            {
                std::array<QPoint, 4> c;
                std::pair<Eigen::Vector3d, Eigen::Vector3d> box;
            };
            std::vector<Moving> moving;
            bool identity_known = om->rename.empty();
            for (const auto& pr : om->pairs) {
                if (!identity_known) break;
                const auto* rp = dynamic_cast<const RadialPair*>(pr.get());
                if (!rp || !rp->real || !QPointEq()(rp->Sb->exact_centre(), rp->Sa->exact_centre())) {
                    identity_known = false;
                    break;
                }
                const StarPatch& S1 = forward ? *rp->Sb : *rp->Sa;
                const StarPatch& S2 = forward ? *rp->Sa : *rp->Sb;
                for (const StarPatch* S : {&S1, &S2}) {
                    const int side = S == &S1 ? s1 : s2;
                    for (const Tet& t : S->tets()) {
                        for (const Vid v : t) {
                            if (v >= geo.Xq[side].size() || !QPointEq()(S->exact(v), geo.Xq[side][v])) {
                                identity_known = false;
                            }
                        }
                    }
                }
                if (!identity_known) break;
                for (size_t f = 0; f < S1.faces().size(); ++f) {
                    const Tri& g = S1.faces()[f];
                    bool same = rp->fixed.count(g) > 0;
                    for (int i = 0; i < 3 && same; ++i) same = QPointEq()(S1.exact(g[i]), S2.exact(g[i]));
                    if (same) continue;
                    Moving m;
                    m.c = {{S1.exact_centre(), S1.exact(g[0]), S1.exact(g[1]), S1.exact(g[2])}};
                    std::vector<PieceVertex> pv;
                    for (const auto& x : m.c) pv.push_back(PieceVertex{0, QBary{}, x});
                    m.box = box_of(pv);
                    moving.push_back(std::move(m));
                }
            }
            const auto tets_overlap_3d = [](const std::array<const QPoint*, 4>& A,
                                            const std::array<const QPoint*, 4>& B) {
                const auto separated_by = [](const std::array<const QPoint*, 4>& P,
                                             const std::array<const QPoint*, 4>& Q) {
                    for (int f = 0; f < 4; ++f) {
                        const QPoint* fc[3];
                        int m = 0;
                        for (int j = 0; j < 4; ++j) {
                            if (j != f) fc[m++] = P[j];
                        }
                        const int in_sg = exact_det_sign(*fc[0], *fc[1], *fc[2], *P[f]);
                        if (in_sg == 0) continue;
                        bool all_out = true;
                        for (int j = 0; j < 4; ++j) {
                            if (exact_det_sign(*fc[0], *fc[1], *fc[2], *Q[j]) == in_sg) {
                                all_out = false;
                                break;
                            }
                        }
                        if (all_out) return true;
                    }
                    return false;
                };
                return !separated_by(A, B) && !separated_by(B, A);
            };

            std::vector<char> tet_moves(T1.size(), 0);
            for (size_t q = 0; q < T1.size(); ++q) {
                Tet tt = T1[q];
                bool renamed = false;
                if (!forward) {
                    for (Vid& v : tt) {
                        if (const auto it = om->rename.find(v); it != om->rename.end()) {
                            v = it->second;
                            renamed = true;
                        }
                    }
                } else if (!om->rename.empty()) {
                    renamed = true;
                }
                bool has_pair = false;
                for (const auto& pr : om->pairs) {
                    if (pr->has(tt, forward)) {
                        has_pair = true;
                        break;
                    }
                }
                bool corner_moves = false;
                for (const Vid v : T1[q]) {
                    if (!geo.stays(v)) corner_moves = true;
                }
                if (!has_pair && !renamed && !corner_moves) {
                    tet_moves[q] = 0;
                    continue;
                }
                if (identity_known && has_pair && !renamed && !corner_moves) {
                    const auto it_after = region_after.find(sorted(T1[q]));
                    if (it_after != region_after.end() && it_after->second == R1[q]) {
                        const std::array<const QPoint*, 4> tq = {{
                            &geo.Xq[s1][T1[q][0]],
                            &geo.Xq[s1][T1[q][1]],
                            &geo.Xq[s1][T1[q][2]],
                            &geo.Xq[s1][T1[q][3]]}};
                        bool hits = false;
                        for (const Moving& m : moving) {
                            if (!boxes_meet(tbox[q], m.box)) continue;
                            if (tets_overlap_3d(tq, {{&m.c[0], &m.c[1], &m.c[2], &m.c[3]}})) {
                                hits = true;
                                break;
                            }
                        }
                        if (!hits) {
                            tet_moves[q] = 0;
                            continue;
                        }
                    }
                }
                tet_moves[q] = 1;
            }
            if (identity_known) {
                for (size_t q = 0; q < T1.size(); ++q) {
                    bool has_pair = false;
                    for (const auto& pr : om->pairs) has_pair = has_pair || pr->has(T1[q], forward);
                    if (has_pair || !tet_moves[q]) continue;
                    Moving m;
                    m.c = {{
                        geo.Xq[s1][T1[q][0]],
                        geo.Xq[s1][T1[q][1]],
                        geo.Xq[s1][T1[q][2]],
                        geo.Xq[s1][T1[q][3]]}};
                    m.box = tbox[q];
                    moving.push_back(std::move(m));
                }
            }

            struct BoundaryFrustum
            {
                std::array<const QPoint*, 3> f;
                int out_sgn = 0;
                std::array<int, 3> cone_sg = {{0, 0, 0}};
                std::pair<Eigen::Vector3d, Eigen::Vector3d> f_box;
            };
            struct DomainCache
            {
                std::vector<size_t> tets;
                bool star = false;
                QPoint centre;
                std::vector<BoundaryFrustum> frustums;
                std::pair<Eigen::Vector3d, Eigen::Vector3d> box;
            };
            constexpr uint32_t kActiveUnion = uint32_t(-2);
            std::map<uint32_t, DomainCache> domains;
            const auto get_domain = [&](const uint32_t reg) -> const DomainCache& {
                const auto it = domains.find(reg);
                if (it != domains.end()) return it->second;
                DomainCache D;
                D.box.first = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
                D.box.second = -D.box.first;
                const bool need_all = (reg == VolumePoint::kAnyRegion && multi_region);
                for (size_t q = 0; q < T1.size(); ++q) {
                    if (reg != VolumePoint::kAnyRegion && reg != kActiveUnion && R1[q] != reg) continue;
                    if (!need_all && !tet_moves[q]) continue;
                    D.tets.push_back(q);
                    D.box.first = D.box.first.cwiseMin(tbox[q].first);
                    D.box.second = D.box.second.cwiseMax(tbox[q].second);
                }
                if (D.tets.empty()) return domains.emplace(reg, std::move(D)).first->second;
                struct FaceRec
                {
                    Tri f;
                    Vid opp = 0;
                    int count = 0;
                };
                std::map<Tri, FaceRec> fmap;
                for (const size_t q : D.tets) {
                    const Tet& t = T1[q];
                    for (int c = 0; c < 4; ++c) {
                        Tri f = {{t[(c + 1) % 4], t[(c + 2) % 4], t[(c + 3) % 4]}};
                        std::sort(f.begin(), f.end());
                        auto& rec = fmap[f];
                        rec.f = f;
                        rec.opp = t[c];
                        ++rec.count;
                    }
                }
                std::vector<std::pair<Tri, int>> bfaces;
                std::map<std::pair<Vid, Vid>, std::vector<size_t>> edge_faces;
                std::set<Vid> bverts;
                for (const auto& [f, rec] : fmap) {
                    if (rec.count != 1) continue;
                    const int in_s = exact_det_sign(
                        geo.Xq[s1][f[0]], geo.Xq[s1][f[1]], geo.Xq[s1][f[2]], geo.Xq[s1][rec.opp]);
                    if (in_s == 0) {
                        bfaces.clear();
                        break;
                    }
                    const size_t idx = bfaces.size();
                    bfaces.emplace_back(f, -in_s);
                    for (int e_i = 0; e_i < 3; ++e_i) {
                        Vid u = f[e_i], v = f[(e_i + 1) % 3];
                        if (u > v) std::swap(u, v);
                        edge_faces[{u, v}].push_back(idx);
                        bverts.insert(f[e_i]);
                    }
                }
                bool closed_connected = !bfaces.empty();
                for (const auto& [edge, inc] : edge_faces) {
                    if (inc.size() != 2) {
                        closed_connected = false;
                        break;
                    }
                }
                if (closed_connected) {
                    std::vector<char> vis(bfaces.size(), 0);
                    std::vector<size_t> st_bfs = {0};
                    vis[0] = 1;
                    size_t reached = 0;
                    while (!st_bfs.empty()) {
                        const size_t u = st_bfs.back();
                        st_bfs.pop_back();
                        ++reached;
                        const Tri& f = bfaces[u].first;
                        for (int e_i = 0; e_i < 3; ++e_i) {
                            Vid a = f[e_i], b = f[(e_i + 1) % 3];
                            if (a > b) std::swap(a, b);
                            for (const size_t nb : edge_faces[{a, b}]) {
                                if (!vis[nb]) {
                                    vis[nb] = 1;
                                    st_bfs.push_back(nb);
                                }
                            }
                        }
                    }
                    if (reached != bfaces.size()) closed_connected = false;
                }
                if (closed_connected) {
                    std::vector<QPoint> cands;
                    for (const Vid v : e.op_vertices) {
                        if (v < geo.Xq[s1].size()) cands.push_back(geo.Xq[s1][v]);
                    }
                    if (e.op_vertices.size() >= 2 && e.op_vertices[0] < geo.Xq[s1].size() &&
                        e.op_vertices[1] < geo.Xq[s1].size()) {
                        QPoint mid;
                        for (int d = 0; d < 3; ++d)
                            mid[d] =
                                (geo.Xq[s1][e.op_vertices[0]][d] + geo.Xq[s1][e.op_vertices[1]][d]) *
                                Rat(0.5);
                        cands.push_back(std::move(mid));
                    }
                    if (!bverts.empty()) {
                        QPoint avg = {{Rat(0.), Rat(0.), Rat(0.)}};
                        for (const Vid v : bverts) {
                            for (int d = 0; d < 3; ++d) avg[d] = avg[d] + geo.Xq[s1][v][d];
                        }
                        const Rat inv(1.0 / double(bverts.size()));
                        for (int d = 0; d < 3; ++d) avg[d] = avg[d] * inv;
                        cands.push_back(std::move(avg));
                    }
                    for (const auto& pr : om->pairs) {
                        if (const auto* rp = dynamic_cast<const RadialPair*>(pr.get())) {
                            cands.push_back((forward ? rp->Sb : rp->Sa)->exact_centre());
                        }
                    }
                    for (const QPoint& o : cands) {
                        bool sees_all = true;
                        for (const auto& [f, out_sgn] : bfaces) {
                            if (exact_det_sign(
                                    geo.Xq[s1][f[0]], geo.Xq[s1][f[1]], geo.Xq[s1][f[2]], o) !=
                                -out_sgn) {
                                sees_all = false;
                                break;
                            }
                        }
                        if (!sees_all) continue;
                        D.star = true;
                        D.centre = o;
                        D.frustums.reserve(bfaces.size());
                        const Rat third = Rat(1.) / Rat(3.);
                        for (const auto& [f, out_sgn] : bfaces) {
                            BoundaryFrustum bf;
                            bf.f = {{&geo.Xq[s1][f[0]], &geo.Xq[s1][f[1]], &geo.Xq[s1][f[2]]}};
                            bf.out_sgn = out_sgn;
                            QPoint fmid;
                            for (int d = 0; d < 3; ++d) {
                                fmid[d] = ((*bf.f[0])[d] + (*bf.f[1])[d] + (*bf.f[2])[d]) * third;
                            }
                            for (int e_i = 0; e_i < 3; ++e_i) {
                                bf.cone_sg[e_i] =
                                    exact_det_sign(o, *bf.f[e_i], *bf.f[(e_i + 1) % 3], fmid);
                            }
                            std::vector<PieceVertex> fv = {
                                PieceVertex{0, QBary{}, *bf.f[0]},
                                PieceVertex{0, QBary{}, *bf.f[1]},
                                PieceVertex{0, QBary{}, *bf.f[2]}};
                            bf.f_box = box_of(fv);
                            D.frustums.push_back(std::move(bf));
                        }
                        break;
                    }
                }
                return domains.emplace(reg, std::move(D)).first->second;
            };

            std::unordered_map<uint64_t, QBary> entry_bary; // by vertex id and tet
            std::vector<std::optional<QTetFrame>> entry_frame(T1.size());
            for (const uint32_t pid : cand) {
                const Poly& P = polys[pid];
                if (identity_known) {
                    std::vector<PieceVertex> pv;
                    for (const uint32_t v : P.v) pv.push_back(PieceVertex{v, QBary{}, pos[v]});
                    const auto pbox = box_of(pv);
                    bool meets = false;
                    for (const Moving& m : moving) {
                        if (!boxes_meet(pbox, m.box)) continue;
                        if (!clip_tet(pv, {{&m.c[0], &m.c[1], &m.c[2], &m.c[3]}}, no_name).empty()) {
                            meets = true;
                            break;
                        }
                    }
                    if (!meets) continue;
                }
                // Every polygon is partitioned against the active union D_ext (`mine` = P \cap
                // D_ext, `rem` = P \setminus D_ext) so mine \sqcup rem == P identically with zero
                // gaps even when histories without exact positions bend interfaces by half-ulp
                // midpoint splits.
                const uint32_t dkey =
                    (P.region == VolumePoint::kAnyRegion && multi_region)
                        ? VolumePoint::kAnyRegion
                        : kActiveUnion;
                const DomainCache& D = get_domain(dkey);
                if (D.tets.empty() || !boxes_meet({P.lo, P.hi}, D.box)) continue;
                const DomainCache& D_ext = D;

                std::vector<PieceVertex> pv;
                pv.reserve(P.v.size());
                for (const uint32_t v : P.v) {
                    pv.push_back(PieceVertex{v, QBary{}, pos[v]});
                }
                const std::pair<Eigen::Vector3d, Eigen::Vector3d> pbox = box_of(pv);
                std::vector<Piece> mine;
                std::vector<size_t> hit_ext;
                Eigen::Vector3d hit_lo =
                    Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
                Eigen::Vector3d hit_hi = -hit_lo;
                for (const size_t q : D.tets) {
                    if (!boxes_meet(pbox, tbox[q])) continue;
                    const Tet& t = T1[q];
                    const std::array<const QPoint*, 4> c = {
                        {&geo.Xq[s1][t[0]], &geo.Xq[s1][t[1]], &geo.Xq[s1][t[2]], &geo.Xq[s1][t[3]]}};
                    auto inside = clip_tet(pv, c, name0);
                    if (inside.empty()) continue;
                    const auto ibox = box_of(inside);
                    hit_lo = hit_lo.cwiseMin(ibox.first);
                    hit_hi = hit_hi.cwiseMax(ibox.second);
                    hit_ext.push_back(q);
                    for (auto& v : inside) {
                        const uint64_t bkey = (uint64_t(v.id) << 20) ^ uint64_t(q);
                        auto it = entry_bary.find(bkey);
                        if (it == entry_bary.end()) {
                            if (!entry_frame[q]) entry_frame[q] = q_frame(*c[0], *c[1], *c[2], *c[3]);
                            it = entry_bary.emplace(bkey, q_barycentric(*entry_frame[q], v.x)).first;
                        }
                        v.b = it->second;
                    }
                    mine.push_back(Piece{t, std::move(inside), pid});
                }
                if (mine.empty()) continue;

                std::vector<std::vector<PieceVertex>> rem;
                if (D_ext.star && hit_ext.size() >= 3) {
                    const Eigen::Vector3d od = to_d(D_ext.centre);
                    const Eigen::Vector3d dlo = hit_lo;
                    const Eigen::Vector3d dhi = hit_hi;
                    const double scale = std::max(
                        {1.0, dlo.cwiseAbs().maxCoeff(), dhi.cwiseAbs().maxCoeff()});
                    const double hit_span = (dhi - dlo).maxCoeff();
                    const double peel_step = std::ldexp(
                        1.0,
                        int(std::floor(std::log2(std::max(hit_span * 0.125, scale * 1e-12)))));
                    std::vector<PieceVertex> core = pv;
                    for (int d = 0; d < 3 && !core.empty(); ++d) {
                        const double lo_cut = (std::floor(dlo[d] / peel_step) - 1.0) * peel_step;
                        const double hi_cut = (std::ceil(dhi[d] / peel_step) + 1.0) * peel_step;
                        const int u = (d + 1) % 3, w = (d + 2) % 3;
                        const auto make_axis_plane = [&](const double val) {
                            std::array<QPoint, 3> ax = {{
                                {{Rat(0.), Rat(0.), Rat(0.)}},
                                {{Rat(0.), Rat(0.), Rat(0.)}},
                                {{Rat(0.), Rat(0.), Rat(0.)}}}};
                            const Rat qv(val);
                            ax[0][d] = qv;
                            ax[1][d] = qv;
                            ax[1][u] = Rat(1.);
                            ax[2][d] = qv;
                            ax[2][w] = Rat(1.);
                            return ax;
                        };
                        if (pbox.first[d] < lo_cut) {
                            const auto axP = make_axis_plane(lo_cut);
                            auto out = clip_plane(core, axP[0], axP[1], axP[2], -1, name0);
                            if (!out.empty()) rem.push_back(std::move(out));
                            core = clip_plane(core, axP[0], axP[1], axP[2], 1, name0);
                        }
                        if (!core.empty() && pbox.second[d] > hi_cut) {
                            const auto axP = make_axis_plane(hi_cut);
                            auto out = clip_plane(core, axP[0], axP[1], axP[2], 1, name0);
                            if (!out.empty()) rem.push_back(std::move(out));
                            core = clip_plane(core, axP[0], axP[1], axP[2], -1, name0);
                        }
                    }
                    if (!core.empty()) {
                        const auto cbox = box_of(core);
                        const std::pair<Eigen::Vector3d, Eigen::Vector3d> pyr_box{
                            cbox.first.cwiseMin(od), cbox.second.cwiseMax(od)};
                        for (const BoundaryFrustum& bf : D_ext.frustums) {
                            if (!boxes_meet(bf.f_box, pyr_box)) continue;
                            auto sub = clip_plane(core, *bf.f[0], *bf.f[1], *bf.f[2], bf.out_sgn, name0);
                            for (int e_i = 0; e_i < 3 && !sub.empty(); ++e_i) {
                                if (bf.cone_sg[e_i] == 0) continue;
                                sub = clip_plane(
                                    sub,
                                    D_ext.centre,
                                    *bf.f[e_i],
                                    *bf.f[(e_i + 1) % 3],
                                    bf.cone_sg[e_i],
                                    name0);
                            }
                            if (!sub.empty()) rem.push_back(std::move(sub));
                        }
                    }
                } else {
                    rem = {pv};
                    for (const size_t q : hit_ext) {
                        const Tet& t = T1[q];
                        const std::array<const QPoint*, 4> c = {
                            {&geo.Xq[s1][t[0]], &geo.Xq[s1][t[1]], &geo.Xq[s1][t[2]], &geo.Xq[s1][t[3]]}};
                        std::vector<std::vector<PieceVertex>> next;
                        for (auto& Q : rem) {
                            if (clip_tet(Q, c, no_name).empty()) {
                                next.push_back(std::move(Q));
                                continue;
                            }
                            std::vector<PieceVertex> cur = Q;
                            for (int f = 0; f < 4 && !cur.empty(); ++f) {
                                std::array<const QPoint*, 3> fc;
                                int m = 0;
                                for (int j = 0; j < 4; ++j) {
                                    if (j != f) fc[m++] = c[j];
                                }
                                const int sg = exact_det_sign(*fc[0], *fc[1], *fc[2], *c[f]);
                                auto out = clip_plane(cur, *fc[0], *fc[1], *fc[2], -sg, name0);
                                if (!out.empty()) next.push_back(std::move(out));
                                cur = clip_plane(cur, *fc[0], *fc[1], *fc[2], sg, name0);
                            }
                        }
                        rem = std::move(next);
                    }
                }
                for (auto& pc : mine) pieces.push_back(std::move(pc));
                rests.push_back(Rest{pid, std::move(rem)});
            }
            if (rests.empty()) continue;
            for (const auto& pc : pieces) {
                for (const auto& v : pc.v) pre_pos.try_emplace(v.id, v.x);
            }
            // through the pairs, as OpMap::apply_with takes a point
            try {
                if (!forward) {
                    for (auto& pc : pieces) {
                        for (Vid& v : pc.t) {
                            if (const auto it = om->rename.find(v); it != om->rename.end()) v = it->second;
                        }
                    }
                }
                const size_t np = om->pairs.size();
                for (size_t i = 0; i < np; ++i) {
                    const auto& pr = om->pairs[forward ? i : np - 1 - i];
                    std::vector<Piece> mapped, other;
                    for (auto& pc : pieces) (pr->has(pc.t, forward) ? mapped : other).push_back(std::move(pc));
                    if (!mapped.empty()) pr->map_pieces(mapped, forward, ctx);
                    pieces = std::move(other);
                    for (auto& pc : mapped) pieces.push_back(std::move(pc));
                }
                if (forward) {
                    for (auto& pc : pieces) {
                        for (Vid& v : pc.t) {
                            for (const auto& [real, nm] : om->rename) {
                                if (v == nm) v = real;
                            }
                        }
                    }
                }
                for (const auto& pc : pieces) {
                    if (!region_after.count(sorted(pc.t))) throw Fail("surfaces: a piece in no tet after");
                }
            } catch (const Fail&) {
                ++st.ops_failed;
                continue;
            }
            st.pieces_mapped += pieces.size();
            ++st.ops_touched;
            for (const auto& pc : pieces) {
                for (const auto& v : pc.v) {
                    ExactPoint Y = geo.place_q(s2, pc.t, v.b);
                    const auto it = fpos.find(v.id);
                    if (it == fpos.end()) {
                        fpos.emplace(v.id, std::move(Y));
                        where.emplace(v.id, std::make_pair(pc.t, v.b));
                    } else if (!QPointEq()(it->second, Y)) {
                        ++st.inconsistent_vertices;
                    }
                }
            }
        }
        for (const auto& r : rests) {
            for (const auto& part : r.parts) {
                for (const auto& v : part) {
                    const auto it = fpos.find(v.id);
                    if (it == fpos.end()) {
                        fpos.emplace(v.id, v.x);
                    } else if (!QPointEq()(it->second, v.x)) {
                        ++st.inconsistent_vertices;
                    }
                }
            }
        }
        for (const auto& r : rests) polys[r.poly].alive = false;

        std::set<uint32_t> rounded;
        // The vertices this operation changed: new, moved or rounded. An untouched polygon was
        // without corners inside its edges before, so only a changed vertex can land in one.
        std::vector<std::pair<uint32_t, Eigen::Vector3d>> changed;
        for (const auto& [id, x] : fpos) {
            if (id >= pos.size() || rounded.count(id) || !QPointEq()(x, pos[id])) {
                changed.emplace_back(id, to_d(x));
            }
        }
        std::vector<uint32_t> around;
        const auto visit = [&](std::array<int64_t, 3> a,
                               std::array<int64_t, 3> b,
                               std::vector<uint32_t>& dst,
                               const std::function<bool(const Poly&)>& meets) {
            for (int d = 0; d < 3; ++d) {
                a[d] = std::max(a[d], k_lo[d]);
                b[d] = std::min(b[d], k_hi[d]);
            }
            for (int64_t x = a[0]; x <= b[0]; ++x) {
                for (int64_t y = a[1]; y <= b[1]; ++y) {
                    for (int64_t z = a[2]; z <= b[2]; ++z) {
                        const auto it = grid.find({{x, y, z}});
                        if (it == grid.end()) continue;
                        auto& bucket = it->second;
                        size_t dead = 0;
                        for (const uint32_t id : bucket) dead += !polys[id].alive;
                        if (2 * dead > bucket.size()) {
                            bucket.erase(
                                std::remove_if(
                                    bucket.begin(),
                                    bucket.end(),
                                    [&](const uint32_t id) { return !polys[id].alive; }),
                                bucket.end());
                        }
                        for (const uint32_t id : bucket) {
                            if (!polys[id].alive || seen_stamp[id] == cur_stamp) continue;
                            if (!meets(polys[id])) continue;
                            seen_stamp[id] = cur_stamp;
                            dst.push_back(id);
                        }
                    }
                }
            }
        };
        {
            next_stamp();
            // Only a polygon whose box holds a changed vertex can need anything: a new vertex can
            // only merge with one of its corners there, a changed one land in one of its edges, a
            // rounded one bend it. The changed vertices by grid cell: each cell scanned once.
            std::unordered_map<std::array<int64_t, 3>, std::vector<Eigen::Vector3d>, KeyHash> by_cell;
            const auto file = [&](const Eigen::Vector3d& d) {
                const auto a = key(d - grid_pad(d)), b = key(d + grid_pad(d));
                for (int64_t x = a[0]; x <= b[0]; ++x) {
                    for (int64_t y = a[1]; y <= b[1]; ++y) {
                        for (int64_t z = a[2]; z <= b[2]; ++z) by_cell[{{x, y, z}}].push_back(d);
                    }
                }
            };
            for (const auto& [id, d] : changed) {
                file(d);
                // and where a moved vertex was: the polygons it is a corner of hold that
                if (id < pos_d.size()) file(pos_d[id]);
            }
            for (auto& [kc, ds] : by_cell) {
                Eigen::Vector3d dlo = ds[0], dhi = ds[0];
                for (const auto& d : ds) {
                    dlo = dlo.cwiseMin(d);
                    dhi = dhi.cwiseMax(d);
                }
                if (ds.size() > 16) {
                    std::sort(
                        ds.begin(),
                        ds.end(),
                        [](const Eigen::Vector3d& x, const Eigen::Vector3d& y) {
                            return x[0] < y[0];
                        });
                }
                visit(kc, kc, around, [&](const Poly& P) {
                    if (!boxes_meet({P.lo, P.hi}, {dlo, dhi})) return false;
                    if (ds.size() <= 16) {
                        for (const auto& d : ds) {
                            if (boxes_meet({P.lo, P.hi}, {d, d})) return true;
                        }
                        return false;
                    }
                    const double pad =
                        std::max(
                            {P.lo.cwiseAbs().maxCoeff(),
                             P.hi.cwiseAbs().maxCoeff(),
                             dlo.cwiseAbs().maxCoeff(),
                             dhi.cwiseAbs().maxCoeff()}) *
                        0x1p-40;
                    auto it = std::lower_bound(
                        ds.begin(),
                        ds.end(),
                        P.lo[0] - pad,
                        [](const Eigen::Vector3d& x, const double v) { return x[0] < v; });
                    for (; it != ds.end() && (*it)[0] <= P.hi[0] + pad; ++it) {
                        if (boxes_meet({P.lo, P.hi}, {*it, *it})) return true;
                    }
                    return false;
                });
            }
        }
        std::unordered_map<QPoint, uint32_t, QPointHash, QPointEq> canon;
        std::unordered_map<uint32_t, uint32_t> rep;
        for (const uint32_t pid : around) {
            for (const uint32_t v : polys[pid].v) {
                const auto [it, fresh] = canon.emplace(pos[v], v);
                if (!fresh && v < it->second) it->second = v;
            }
        }
        for (const auto& [id, x] : fpos) {
            const auto [it, fresh] = canon.emplace(x, id);
            if (!fresh && id < it->second) it->second = id;
        }
        for (const uint32_t pid : around) {
            for (const uint32_t v : polys[pid].v) rep[v] = canon.at(pos[v]);
        }
        for (const auto& [id, x] : fpos) rep[id] = canon.at(x);
        const auto R = [&](const uint32_t id) { return rep.count(id) ? rep.at(id) : id; };

        if (pos.size() < ctx.next_id) {
            pos.resize(ctx.next_id, ExactPoint{});
            pos_d.resize(ctx.next_id, Eigen::Vector3d::Zero());
            pos_ver.resize(ctx.next_id, 1);
        }
        for (const auto& [id, x] : fpos) {
            const uint32_t rid = rep.at(id);
            if (!QPointEq()(pos[rid], x)) ++pos_ver[rid];
            pos[rid] = x;
            pos_d[rid] = to_d(x);
        }

        struct NewPoly
        {
            std::vector<uint32_t> v;
            uint32_t sheet, region;
            uint64_t affine_tag;
        };
        std::vector<NewPoly> made;
        const auto add = [&](const std::vector<uint32_t>& ids,
                             const uint32_t sheet,
                             const uint32_t region,
                             const uint64_t affine_tag) {
            std::vector<uint32_t> v;
            for (const uint32_t id : ids) {
                const uint32_t r = R(id);
                if (v.empty() || v.back() != r) v.push_back(r);
            }
            while (v.size() > 1 && v.front() == v.back()) v.pop_back();
            if (v.size() >= 3) made.push_back(NewPoly{std::move(v), sheet, region, affine_tag});
        };
        for (const auto& dp : direct_pieces) {
            add(dp.ids, dp.sheet, dp.region, dp.affine_tag);
        }
        for (const auto& pc : pieces) {
            std::vector<uint32_t> ids;
            ids.reserve(pc.v.size());
            bool all_stayed = !pc.v.empty();
            for (const auto& v : pc.v) {
                ids.push_back(v.id);
                if (all_stayed) {
                    const auto pit = pre_pos.find(v.id);
                    const auto fit = fpos.find(v.id);
                    if (pit == pre_pos.end() || fit == fpos.end() ||
                        !QPointEq()(pit->second, fit->second)) {
                        all_stayed = false;
                    }
                }
            }
            const uint64_t ptag =
                all_stayed ? polys[pc.poly].affine_tag : next_affine_tag++;
            add(ids, polys[pc.poly].sheet, region_after.at(sorted(pc.t)), ptag);
        }
        for (const auto& r : rests) {
            for (const auto& part : r.parts) {
                std::vector<uint32_t> ids;
                ids.reserve(part.size());
                for (const auto& v : part) ids.push_back(v.id);
                const uint32_t reg =
                    (polys[r.poly].region == VolumePoint::kAnyRegion && !multi_region)
                        ? R1[0]
                        : polys[r.poly].region;
                add(ids, polys[r.poly].sheet, reg, polys[r.poly].affine_tag);
            }
        }
        // No corner of a polygon inside another's edge: a vertex in the neighborhood that lies
        // strictly inside an edge of another polygon goes into that edge. The polygons made
        // against every vertex around; those around, untouched, against the changed ones only.
        const auto insert_on_edges = [&](const bool only_rounded) -> size_t {
            const size_t inserted_before = st.inserted_on_edges;
            const auto holds_rounded = [&](const std::vector<uint32_t>& v) {
                for (const uint32_t x : v) {
                    if (rounded.count(x)) return true;
                }
                return false;
            };
            constexpr double eps = std::numeric_limits<double>::epsilon();
            std::set<uint32_t> cand_v, changed_v;
            std::unordered_set<std::array<int64_t, 3>, KeyHash> edge_cells;
            const auto mark_edge_cells = [&](const std::vector<uint32_t>& v, const bool remap) {
                if (v.size() < 2) return;
                for (size_t i = 0; i < v.size(); ++i) {
                    const uint32_t a = remap ? R(v[i]) : v[i];
                    const uint32_t b = remap ? R(v[(i + 1) % v.size()]) : v[(i + 1) % v.size()];
                    const Eigen::Vector3d& da = pos_d[a];
                    const Eigen::Vector3d& db = pos_d[b];
                    const Eigen::Vector3d dab = db - da;
                    const double Mab = std::max(da.cwiseAbs().maxCoeff(), db.cwiseAbs().maxCoeff());
                    const Eigen::Vector3d ep =
                        grid_pad(da).cwiseMax(grid_pad(db)) +
                        Eigen::Vector3d::Constant(32.0 * eps * Mab + 1e-280);
                    const int64_t nsteps = std::max<int64_t>(
                        1,
                        std::min<int64_t>(
                            1024, int64_t(std::ceil(dab.cwiseAbs().maxCoeff() / h))));
                    for (int64_t s = 0; s < nsteps; ++s) {
                        const double t0 = double(s) / double(nsteps);
                        const double t1 = double(s + 1) / double(nsteps);
                        const Eigen::Vector3d p0 = da + t0 * dab;
                        const Eigen::Vector3d p1 = da + t1 * dab;
                        auto ka = key(p0.cwiseMin(p1) - ep);
                        auto kb = key(p0.cwiseMax(p1) + ep);
                        for (int d = 0; d < 3; ++d) {
                            ka[d] = std::max(ka[d], k_lo[d]);
                            kb[d] = std::min(kb[d], k_hi[d]);
                        }
                        for (int64_t x = ka[0]; x <= kb[0]; ++x) {
                            for (int64_t y = ka[1]; y <= kb[1]; ++y) {
                                for (int64_t z = ka[2]; z <= kb[2]; ++z) {
                                    edge_cells.insert({{x, y, z}});
                                }
                            }
                        }
                    }
                }
            };
            for (const auto& m : made) {
                for (const uint32_t v : m.v) cand_v.insert(v);
                if (!only_rounded || holds_rounded(m.v)) mark_edge_cells(m.v, false);
            }
            for (const uint32_t id : around) {
                for (const uint32_t v : polys[id].v) cand_v.insert(R(v));
                if (only_rounded && holds_rounded(polys[id].v)) mark_edge_cells(polys[id].v, true);
            }
            if (!edge_cells.empty()) {
                next_stamp();
                for (const auto& kc : edge_cells) {
                    const auto it = grid.find(kc);
                    if (it == grid.end()) continue;
                    auto& bucket = it->second;
                    size_t dead = 0;
                    for (const uint32_t id : bucket) dead += !polys[id].alive;
                    if (2 * dead > bucket.size()) {
                        bucket.erase(
                            std::remove_if(
                                bucket.begin(),
                                bucket.end(),
                                [&](const uint32_t id) { return !polys[id].alive; }),
                            bucket.end());
                    }
                    for (const uint32_t id : bucket) {
                        if (!polys[id].alive || seen_stamp[id] == cur_stamp) continue;
                        seen_stamp[id] = cur_stamp;
                        for (const uint32_t v : polys[id].v) {
                            const uint32_t r = R(v);
                            auto ck = key(pos_d[r]);
                            for (int d = 0; d < 3; ++d) {
                                ck[d] = std::clamp(ck[d], k_lo[d], k_hi[d]);
                            }
                            if (edge_cells.count(ck)) cand_v.insert(r);
                        }
                    }
                }
            }
            for (const auto& [id, d] : changed) {
                changed_v.insert(R(id));
            }
            const std::vector<uint32_t> placed(cand_v.begin(), cand_v.end());
            bool has_vg_box = false;
            Eigen::Vector3d vg_lo = blo, vg_hi = bhi;
            const auto expand_vg = [&](const uint32_t id) {
                const Eigen::Vector3d& d = pos_d[id];
                if (!has_vg_box) {
                    vg_lo = vg_hi = d;
                    has_vg_box = true;
                } else {
                    vg_lo = vg_lo.cwiseMin(d);
                    vg_hi = vg_hi.cwiseMax(d);
                }
            };
            for (const uint32_t id : placed) expand_vg(id);
            for (const uint32_t id : changed_v) expand_vg(id);
            if (only_rounded) {
                for (const uint32_t x : rounded) expand_vg(R(x));
            }
            const double div = std::clamp(
                std::cbrt(double(std::max<size_t>(placed.size(), 1))), 4.0, 64.0);
            const double cell = std::max((vg_hi - vg_lo).maxCoeff() / div, 1e-12);
            const auto vkey = [&](const Eigen::Vector3d& x) {
                std::array<int64_t, 3> kk;
                for (int d = 0; d < 3; ++d) {
                    const double f = std::floor((x[d] - vg_lo[d]) / cell);
                    kk[d] = int64_t(std::max(-4e15, std::min(4e15, f)));
                }
                return kk;
            };
            std::unordered_map<std::array<int64_t, 3>, std::vector<uint32_t>, KeyHash> vg;
            for (const uint32_t id : placed) vg[vkey(pos_d[id])].push_back(id);
            const std::vector<uint32_t> changed_list(changed_v.begin(), changed_v.end());
            std::unordered_map<std::array<int64_t, 3>, std::vector<uint32_t>, KeyHash> vg_changed;
            for (const uint32_t id : changed_list) vg_changed[vkey(pos_d[id])].push_back(id);
            struct MpzScratch
            {
                mpz_t ab_n[3];
                mpz_t z[6];
                MpzScratch()
                {
                    for (auto& x : ab_n) mpz_init(x);
                    for (auto& x : z) mpz_init(x);
                }
                ~MpzScratch()
                {
                    for (auto& x : ab_n) mpz_clear(x);
                    for (auto& x : z) mpz_clear(x);
                }
            } mpz_sc;
            const auto diff_num = [](mpz_t dst, const Rat& q, const Rat& p) {
                mpz_mul(dst, mpq_numref(q.value), mpq_denref(p.value));
                mpz_submul(dst, mpq_numref(p.value), mpq_denref(q.value));
            };
            const auto fix = [&](std::vector<uint32_t>& v, const auto& vg, const std::vector<uint32_t>& all) {
                if (all.empty() || v.size() < 2) return;
                std::vector<uint32_t> out;
                for (size_t i = 0; i < v.size(); ++i) {
                    const uint32_t a = v[i], b = v[(i + 1) % v.size()];
                    out.push_back(a);
                    const Eigen::Vector3d& da = pos_d[a];
                    const Eigen::Vector3d& db = pos_d[b];
                    const Eigen::Vector3d dab = db - da;
                    const double abn = dab.norm();
                    const double Mab = std::max(da.cwiseAbs().maxCoeff(), db.cwiseAbs().maxCoeff());
                    const Eigen::Vector3d lo = da.cwiseMin(db), hi = da.cwiseMax(db);
                    const double pad = 16 * eps * Mab + 1e-290;
                    const auto ka = vkey(lo - Eigen::Vector3d::Constant(pad)),
                               kb = vkey(hi + Eigen::Vector3d::Constant(pad));
                    std::vector<uint32_t> on;
                    bool ab_ready = false;
                    int dom = 0, s_dom = 0;
                    double ncells = 1;
                    for (int d = 0; d < 3; ++d) ncells *= double(kb[d] - ka[d] + 1);
                    std::vector<const std::vector<uint32_t>*> buckets;
                    if (ncells <= 64.0) {
                        for (int64_t x = ka[0]; x <= kb[0]; ++x) {
                            for (int64_t y = ka[1]; y <= kb[1]; ++y) {
                                for (int64_t z = ka[2]; z <= kb[2]; ++z) {
                                    const auto it = vg.find({{x, y, z}});
                                    if (it != vg.end()) buckets.push_back(&it->second);
                                }
                            }
                        }
                    } else if (all.size() <= 64) {
                        buckets.push_back(&all);
                    } else {
                        const double spad =
                            4.0 * pad +
                            16.0 * eps *
                                std::max(
                                    {Mab,
                                     vg_lo.cwiseAbs().maxCoeff(),
                                     vg_hi.cwiseAbs().maxCoeff()}) +
                            1e-280;
                        double t_lo = 0.0, t_hi = 1.0;
                        bool hits_vg = true;
                        for (int d = 0; d < 3; ++d) {
                            const double L = vg_lo[d] - spad - da[d];
                            const double U = vg_hi[d] + spad - da[d];
                            if (std::abs(dab[d]) <= 1e-290) {
                                if (L > 0.0 || U < 0.0) {
                                    hits_vg = false;
                                    break;
                                }
                            } else {
                                double s0 = L / dab[d], s1 = U / dab[d];
                                if (s0 > s1) std::swap(s0, s1);
                                const double dt0 = 8.0 * eps * std::abs(s0) + 1e-14;
                                const double dt1 = 8.0 * eps * std::abs(s1) + 1e-14;
                                t_lo = std::max(t_lo, s0 - dt0);
                                t_hi = std::min(t_hi, s1 + dt1);
                                if (t_lo > t_hi) {
                                    hits_vg = false;
                                    break;
                                }
                            }
                        }
                        if (hits_vg) {
                            const Eigen::Vector3d qa = da + t_lo * dab;
                            const Eigen::Vector3d qb = da + t_hi * dab;
                            const int64_t nsteps = std::max<int64_t>(
                                1,
                                std::min<int64_t>(
                                    128,
                                    int64_t(std::ceil((qb - qa).cwiseAbs().maxCoeff() / cell))));
                            const Eigen::Vector3d step_pad =
                                Eigen::Vector3d::Constant(2.0 * pad + 16.0 * eps * Mab + 1e-280);
                            std::unordered_set<const std::vector<uint32_t>*> seen_b;
                            for (int64_t s = 0; s < nsteps; ++s) {
                                const double u0 =
                                    t_lo + (t_hi - t_lo) * (double(s) / double(nsteps));
                                const double u1 =
                                    t_lo + (t_hi - t_lo) * (double(s + 1) / double(nsteps));
                                const Eigen::Vector3d p0 = da + u0 * dab;
                                const Eigen::Vector3d p1 = da + u1 * dab;
                                const auto sa = vkey(p0.cwiseMin(p1) - step_pad);
                                const auto sb = vkey(p0.cwiseMax(p1) + step_pad);
                                for (int64_t x = sa[0]; x <= sb[0]; ++x) {
                                    for (int64_t y = sa[1]; y <= sb[1]; ++y) {
                                        for (int64_t z = sa[2]; z <= sb[2]; ++z) {
                                            const auto it = vg.find({{x, y, z}});
                                            if (it != vg.end() &&
                                                seen_b.insert(&it->second).second) {
                                                buckets.push_back(&it->second);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (const auto* bucket : buckets) {
                        for (const uint32_t w : *bucket) {
                            if (w == a || w == b) continue;
                            const Eigen::Vector3d& dw = pos_d[w];
                            if (((dw.array() < lo.array() - pad) ||
                                 (dw.array() > hi.array() + pad))
                                    .any()) {
                                continue;
                            }
                            const Eigen::Vector3d daw = dw - da;
                            const double M = std::max(Mab, dw.cwiseAbs().maxCoeff());
                            const double cerr =
                                24 * eps * (abn * daw.norm() + M * (abn + daw.norm())) + 1e-290;
                            if (dab.cross(daw).cwiseAbs().maxCoeff() > cerr) continue;
                            const double ddot = dab.dot(daw);
                            if (ddot <= -cerr || ddot >= abn * abn + cerr) continue;
                            const QPoint& A = pos[a];
                            const QPoint& B = pos[b];
                            const QPoint& W = pos[w];
                            if (!ab_ready) {
                                for (int d = 0; d < 3; ++d) diff_num(mpz_sc.ab_n[d], B[d], A[d]);
                                dom = 0;
                                if (std::abs(dab[1]) > std::abs(dab[dom]) &&
                                    mpz_sgn(mpz_sc.ab_n[1]) != 0)
                                    dom = 1;
                                if (std::abs(dab[2]) > std::abs(dab[dom]) &&
                                    mpz_sgn(mpz_sc.ab_n[2]) != 0)
                                    dom = 2;
                                if (mpz_sgn(mpz_sc.ab_n[dom]) == 0) {
                                    for (int d = 0; d < 3; ++d) {
                                        if (mpz_sgn(mpz_sc.ab_n[d]) != 0) dom = d;
                                    }
                                }
                                s_dom = mpz_sgn(mpz_sc.ab_n[dom]);
                                ab_ready = true;
                            }
                            if (s_dom == 0) continue;
                            const double d_tol = 4.0 * eps * M + 1e-290;
                            if (s_dom > 0) {
                                if (dw[dom] <= da[dom] - d_tol || dw[dom] >= db[dom] + d_tol) {
                                    continue;
                                }
                                if (dw[dom] <= da[dom] + d_tol &&
                                    !(mpq_cmp(A[dom].value, W[dom].value) < 0)) {
                                    continue;
                                }
                                if (dw[dom] >= db[dom] - d_tol &&
                                    !(mpq_cmp(W[dom].value, B[dom].value) < 0)) {
                                    continue;
                                }
                            } else {
                                if (dw[dom] <= db[dom] - d_tol || dw[dom] >= da[dom] + d_tol) {
                                    continue;
                                }
                                if (dw[dom] <= db[dom] + d_tol &&
                                    !(mpq_cmp(B[dom].value, W[dom].value) < 0)) {
                                    continue;
                                }
                                if (dw[dom] >= da[dom] - d_tol &&
                                    !(mpq_cmp(W[dom].value, A[dom].value) < 0)) {
                                    continue;
                                }
                            }
                            diff_num(mpz_sc.z[0], W[dom], A[dom]);
                            const auto collin_axis = [&](const int u) {
                                diff_num(mpz_sc.z[1], W[u], A[u]);
                                const int s1 = s_dom * mpz_sgn(mpz_sc.z[1]);
                                const int s2 = mpz_sgn(mpz_sc.ab_n[u]) * mpz_sgn(mpz_sc.z[0]);
                                if (s1 != s2) return false;
                                if (s1 == 0) return true;
                                mpz_mul(mpz_sc.z[2], mpz_sc.ab_n[dom], mpz_sc.z[1]);
                                mpz_mul(
                                    mpz_sc.z[3],
                                    mpq_denref(B[u].value),
                                    mpq_denref(W[dom].value));
                                mpz_mul(mpz_sc.z[4], mpz_sc.z[2], mpz_sc.z[3]);
                                mpz_mul(mpz_sc.z[2], mpz_sc.ab_n[u], mpz_sc.z[0]);
                                mpz_mul(
                                    mpz_sc.z[3],
                                    mpq_denref(B[dom].value),
                                    mpq_denref(W[u].value));
                                mpz_mul(mpz_sc.z[5], mpz_sc.z[2], mpz_sc.z[3]);
                                return mpz_cmp(mpz_sc.z[4], mpz_sc.z[5]) == 0;
                            };
                            const int u1 = (dom + 1) % 3, u2 = (dom + 2) % 3;
                            if (!collin_axis(u1) || !collin_axis(u2)) continue;
                            on.push_back(w);
                        }
                    }
                    if (on.size() > 1) {
                        std::sort(on.begin(), on.end(), [&](const uint32_t x, const uint32_t y) {
                            if (x == y) return false;
                            const double dx = pos_d[x][dom], dy = pos_d[y][dom];
                            const double stol =
                                4.0 * eps * std::max(std::abs(dx), std::abs(dy)) + 1e-290;
                            if (std::abs(dx - dy) > stol) {
                                return s_dom > 0 ? (dx < dy) : (dy < dx);
                            }
                            return s_dom > 0 ? (mpq_cmp(pos[x][dom].value, pos[y][dom].value) < 0)
                                             : (mpq_cmp(pos[y][dom].value, pos[x][dom].value) < 0);
                        });
                    }
                    for (const uint32_t w : on) {
                        if (out.back() != w) {
                            out.push_back(w);
                            ++st.inserted_on_edges;
                        }
                    }
                }
                v = std::move(out);
            };
            // after rounding: a polygon holding a rounded vertex against every vertex around, the
            // others against the rounded ones only (one may have landed on an edge of theirs)
            std::vector<uint32_t> rounded_list;
            std::unordered_map<std::array<int64_t, 3>, std::vector<uint32_t>, KeyHash> vg_rounded;
            if (only_rounded) {
                for (const uint32_t x : rounded) {
                    const uint32_t r = R(x);
                    rounded_list.push_back(r);
                    vg_rounded[vkey(pos_d[r])].push_back(r);
                }
            }
            for (auto& m : made) {
                if (!only_rounded || holds_rounded(m.v)) {
                    fix(m.v, vg, placed);
                } else if (!rounded_list.empty()) {
                    fix(m.v, vg_rounded, rounded_list);
                }
            }
            for (const uint32_t id : around) {
                if (only_rounded) {
                    auto& v = polys[id].v;
                    const size_t before = v.size();
                    if (holds_rounded(v)) {
                        fix(v, vg, placed);
                    } else if (!rounded_list.empty()) {
                        fix(v, vg_rounded, rounded_list);
                    }
                    if (v.size() != before) insert(id);
                    continue;
                }
                auto& v = polys[id].v;
                std::vector<uint32_t> w;
                for (const uint32_t x : v) {
                    const uint32_t r = R(x);
                    if (w.empty() || w.back() != r) w.push_back(r);
                }
                while (w.size() > 1 && w.front() == w.back()) w.pop_back();
                const bool renamed = w != v;
                v = std::move(w);
                const size_t before = v.size();
                if (!vg_changed.empty()) {
                    fix(v, vg_changed, changed_list);
                }
                if (renamed || v.size() != before) insert(id);
            }
            return st.inserted_on_edges - inserted_before;
        };
        insert_on_edges(false);
        const auto split_poly_set = [&](const std::set<uint32_t>& which) {
            if (which.empty()) return;
            const auto holds = [&](const std::vector<uint32_t>& v) {
                for (const uint32_t x : v) {
                    if (which.count(x)) return true;
                }
                return false;
            };
            std::vector<NewPoly> split;
            split.reserve(made.size());
            for (auto& mp : made) {
                if (!holds(mp.v)) {
                    split.push_back(std::move(mp));
                    continue;
                }
                if (mp.v.size() == 3) {
                    if (!collinear(pos[mp.v[0]], pos[mp.v[1]], pos[mp.v[2]])) {
                        split.push_back(std::move(mp));
                    }
                    continue;
                }
                for (const auto& t : triangulate_convex(mp.v, pos)) {
                    split.push_back(NewPoly{{t[0], t[1], t[2]}, mp.sheet, mp.region, mp.affine_tag});
                }
            }
            made = std::move(split);
            for (const uint32_t id : around) {
                std::vector<uint32_t> v;
                v.reserve(polys[id].v.size());
                for (const uint32_t x : polys[id].v) v.push_back(R(x));
                if (!holds(v)) continue;
                if (v.size() == 3) {
                    if (collinear(pos[v[0]], pos[v[1]], pos[v[2]])) {
                        polys[id].alive = false;
                    } else if (v != polys[id].v) {
                        polys[id].v = std::move(v);
                        insert(id);
                    }
                    continue;
                }
                polys[id].alive = false;
                for (const auto& t : triangulate_convex(v, pos)) {
                    made.push_back(
                        NewPoly{{t[0], t[1], t[2]}, polys[id].sheet, polys[id].region, polys[id].affine_tag});
                }
            }
            around.erase(
                std::remove_if(
                    around.begin(),
                    around.end(),
                    [&](const uint32_t id) { return !polys[id].alive; }),
                around.end());
        };

        // Bounded sizes: a vertex this operation placed whose exact coordinates have grown past
        // kLimbs limbs is rounded -- through a tet, in its barycentric coordinates there, in a
        // canonical order (by vertex, the largest taking one minus the others: the same in every
        // tet it is in, a zero kept zero, so it stays on the faces it is on); outside the moving
        // tets, each coordinate to kTerms doubles. Every >3-gon holding a candidate vertex is
        // triangulated first on the exact unrounded points (where every polygon is planar and
        // convex), and each rounding is accepted only if it collides with no other vertex and
        // keeps every incident triangle's normal oriented with its exact unrounded normal
        // (escalating precision or keeping exact coordinates on ultra-thin slivers).
        {
            constexpr size_t kLimbs = 20;
            const auto limbs = [](const ExactPoint& x) {
                size_t n = 0;
                for (const auto& c : x) {
                    n = std::max(n, mpz_size(mpq_numref(c.value)) + mpz_size(mpq_denref(c.value)));
                }
                return n;
            };
            std::set<uint32_t> cand_round;
            for (const auto& [cid, cd] : changed) {
                const uint32_t id = R(cid);
                if (limbs(pos[id]) > kLimbs) cand_round.insert(id);
            }
            if (!cand_round.empty()) {
                using Nz = std::vector<std::pair<Vid, Rat>>;
                const auto nonzero = [](const Tet& t, const QBary& b) {
                    Nz nz;
                    for (int c = 0; c < 4; ++c) {
                        if (b[c].get_sign() > 0) nz.emplace_back(t[c], b[c]);
                    }
                    std::sort(nz.begin(), nz.end(), [](const auto& a, const auto& c) {
                        return a.first < c.first;
                    });
                    return nz;
                };
                const auto nz_less = [](const Nz& a, const Nz& b) {
                    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                        if (a[i].first != b[i].first) return a[i].first < b[i].first;
                        if (!(a[i].second == b[i].second)) return a[i].second < b[i].second;
                    }
                    return a.size() < b.size();
                };
                std::unordered_map<uint32_t, Nz> where_r;
                for (const auto& [wid, tb] : where) {
                    Nz nz = nonzero(tb.first, tb.second);
                    const auto [it, fresh] = where_r.emplace(rep.at(wid), nz);
                    if (!fresh && nz_less(nz, it->second)) it->second = std::move(nz);
                }
                for (const uint32_t id : cand_round) {
                    if (where_r.find(id) == where_r.end()) {
                        if (const auto loc = geo.locate_q_strict(
                                s2, T2, pos[id], [](size_t) { return true; })) {
                            where_r.emplace(id, nonzero(T2[loc->first], loc->second));
                        }
                    }
                }

                const auto make_rounded = [&](const uint32_t id, const size_t terms) {
                    const auto w = where_r.find(id);
                    if (w == where_r.end()) return round_terms(pos[id], terms);
                    Nz nz = w->second;
                    size_t m = 0;
                    for (size_t i = 1; i < nz.size(); ++i) {
                        if (nz[i].second > nz[m].second) m = i;
                    }
                    Rat rest(0.);
                    for (size_t i = 0; i < nz.size(); ++i) {
                        if (i == m) continue;
                        nz[i].second = round_terms(nz[i].second, terms);
                        if (nz[i].second.get_sign() < 0) nz[i].second = Rat(0.);
                        rest = rest + nz[i].second;
                    }
                    nz[m].second = Rat(1.) - rest;
                    ExactPoint y = {{Rat(0.), Rat(0.), Rat(0.)}};
                    for (const auto& [v, c] : nz) {
                        for (int d = 0; d < 3; ++d) y[d] = y[d] + c * geo.Xq[s2][v][d];
                    }
                    return y;
                };

                for (auto it = cand_round.begin(); it != cand_round.end();) {
                    const uint32_t id = *it;
                    const ExactPoint y4 = make_rounded(id, 4);
                    if (limbs(y4) >= limbs(pos[id]) || QPointEq()(y4, pos[id])) {
                        it = cand_round.erase(it);
                    } else {
                        ++it;
                    }
                }

                if (!cand_round.empty()) {
                    split_poly_set(cand_round);

                    const auto cross3 = [](const ExactPoint& a, const ExactPoint& b, const ExactPoint& c) {
                        Rat ab[3], ac[3];
                        for (int d = 0; d < 3; ++d) {
                            ab[d] = b[d] - a[d];
                            ac[d] = c[d] - a[d];
                        }
                        return ExactPoint{{
                            ab[1] * ac[2] - ab[2] * ac[1],
                            ab[2] * ac[0] - ab[0] * ac[2],
                            ab[0] * ac[1] - ab[1] * ac[0]}};
                    };

                    constexpr double eps_r = std::numeric_limits<double>::epsilon();
                    struct IncTri
                    {
                        std::array<uint32_t, 3> v;
                        std::array<char, 3> axis_zero;
                        mutable std::optional<ExactPoint> n0;
                        mutable std::optional<Rat> n0_sq;
                        mutable std::optional<Rat> edge2;
                        mutable std::array<Rat, 3> edge2_2d;
                        Eigen::Vector3d dn0;
                        double dn0_norm = 0;
                        double cerr0 = 0;
                    };
                    std::vector<IncTri> inc_tris;
                    std::unordered_map<uint32_t, std::vector<size_t>> inc_of;
                    std::unordered_map<QPoint, uint32_t, QPointHash, QPointEq> occupied;
                    const auto reg_tri = [&](const std::vector<uint32_t>& v) {
                        for (const uint32_t x : v) {
                            occupied.emplace(pos[x], x);
                        }
                        if (v.size() != 3) return;
                        bool any = false;
                        for (const uint32_t x : v) {
                            if (cand_round.count(x)) any = true;
                        }
                        if (!any) return;
                        const size_t ti = inc_tris.size();
                        const Eigen::Vector3d& d0 = pos_d[v[0]];
                        const Eigen::Vector3d& d1 = pos_d[v[1]];
                        const Eigen::Vector3d& d2 = pos_d[v[2]];
                        const Eigen::Vector3d e01 = d1 - d0, e02 = d2 - d0;
                        const Eigen::Vector3d dn0 = e01.cross(e02);
                        const double e01n = e01.norm(), e20n = e02.norm();
                        const double M0 = std::max(
                            {d0.cwiseAbs().maxCoeff(), d1.cwiseAbs().maxCoeff(), d2.cwiseAbs().maxCoeff()});
                        const double cerr0 =
                            64.0 * eps_r * (e01n * e20n + M0 * (e01n + e20n)) + 1e-290;
                        std::array<char, 3> az = {{0, 0, 0}};
                        for (int d = 0; d < 3; ++d) {
                            const int u1 = (d + 1) % 3, u2 = (d + 2) % 3;
                            const bool eq1 =
                                mpq_equal(pos[v[0]][u1].value, pos[v[1]][u1].value) &&
                                mpq_equal(pos[v[0]][u1].value, pos[v[2]][u1].value);
                            const bool eq2 =
                                mpq_equal(pos[v[0]][u2].value, pos[v[1]][u2].value) &&
                                mpq_equal(pos[v[0]][u2].value, pos[v[2]][u2].value);
                            if (eq1 || eq2) az[d] = 1;
                        }
                        inc_tris.push_back(IncTri{
                            {{v[0], v[1], v[2]}},
                            az,
                            std::nullopt,
                            std::nullopt,
                            std::nullopt,
                            {{Rat(0.), Rat(0.), Rat(0.)}},
                            dn0,
                            dn0.norm(),
                            cerr0});
                        for (const uint32_t x : v) {
                            if (cand_round.count(x)) inc_of[x].push_back(ti);
                        }
                    };
                    for (const auto& mp : made) reg_tri(mp.v);
                    for (const uint32_t pid : around) {
                        if (polys[pid].alive) reg_tri(polys[pid].v);
                    }
                    const auto collides_grid = [&](const ExactPoint& y, const Eigen::Vector3d& dy) {
                        const auto ka = key(dy - grid_pad(dy));
                        const auto kb = key(dy + grid_pad(dy));
                        for (int64_t gx = ka[0]; gx <= kb[0]; ++gx) {
                            for (int64_t gy = ka[1]; gy <= kb[1]; ++gy) {
                                for (int64_t gz = ka[2]; gz <= kb[2]; ++gz) {
                                    const auto git = grid.find({{gx, gy, gz}});
                                    if (git == grid.end()) continue;
                                    for (const uint32_t pid : git->second) {
                                        if (!polys[pid].alive) continue;
                                        for (const uint32_t vx : polys[pid].v) {
                                            const uint32_t rx = R(vx);
                                            if (QPointEq()(pos[rx], y)) return true;
                                        }
                                    }
                                }
                            }
                        }
                        return false;
                    };

                    const Rat k64_r(64.);
                    for (const uint32_t id : cand_round) {
                        const size_t cur_limbs = limbs(pos[id]);
                        for (const size_t terms : {size_t(4), size_t(8), size_t(12)}) {
                            ExactPoint y = make_rounded(id, terms);
                            if (limbs(y) >= cur_limbs || QPointEq()(y, pos[id])) break;
                            const Eigen::Vector3d dy = to_d(y);
                            if (occupied.count(y) || collides_grid(y, dy)) continue;
                            Rat dr_sq[3];
                            Rat rem2(0.);
                            for (int d = 0; d < 3; ++d) {
                                const Rat dr = y[d] - pos[id][d];
                                dr_sq[d] = dr * dr;
                                rem2 = rem2 + dr_sq[d];
                            }
                            const double rem_d =
                                std::abs((y[0] - pos[id][0]).to_double()) +
                                std::abs((y[1] - pos[id][1]).to_double()) +
                                std::abs((y[2] - pos[id][2]).to_double());
                            bool ok = true;
                            if (const auto it = inc_of.find(id); it != inc_of.end()) {
                                for (const size_t ti : it->second) {
                                    const IncTri& T = inc_tris[ti];
                                    const ExactPoint& A = (T.v[0] == id) ? y : pos[T.v[0]];
                                    const ExactPoint& B = (T.v[1] == id) ? y : pos[T.v[1]];
                                    const ExactPoint& C = (T.v[2] == id) ? y : pos[T.v[2]];
                                    if (T.dn0_norm > T.cerr0 + 1e-100 && rem_d > 0.0) {
                                        const Eigen::Vector3d& da = (T.v[0] == id) ? dy : pos_d[T.v[0]];
                                        const Eigen::Vector3d& db = (T.v[1] == id) ? dy : pos_d[T.v[1]];
                                        const Eigen::Vector3d& dc = (T.v[2] == id) ? dy : pos_d[T.v[2]];
                                        const Eigen::Vector3d e1 = db - da, e2 = dc - da;
                                        const Eigen::Vector3d dcr = e1.cross(e2);
                                        const double e1n = e1.norm(), e2n = e2.norm();
                                        const double M = std::max({
                                            da.cwiseAbs().maxCoeff(),
                                            db.cwiseAbs().maxCoeff(),
                                            dc.cwiseAbs().maxCoeff()});
                                        const double cerr =
                                            64 * eps_r * (e1n * e2n + M * (e1n + e2n)) + 1e-290;
                                        const double move_bound =
                                            16.0 * rem_d * (e1n + e2n + 1e-300);
                                        int dom_d = 0;
                                        if (std::abs(T.dn0[1]) > std::abs(T.dn0[dom_d])) dom_d = 1;
                                        if (std::abs(T.dn0[2]) > std::abs(T.dn0[dom_d])) dom_d = 2;
                                        if (std::abs(T.dn0[dom_d]) - T.cerr0 > move_bound &&
                                            std::abs(dcr[dom_d]) > cerr &&
                                            dcr[dom_d] * T.dn0[dom_d] > 0.0) {
                                            continue;
                                        }
                                    }
                                    if (!T.n0) {
                                        T.n0 = cross3(pos[T.v[0]], pos[T.v[1]], pos[T.v[2]]);
                                        const ExactPoint& tn = *T.n0;
                                        T.n0_sq = tn[0] * tn[0] + tn[1] * tn[1] + tn[2] * tn[2];
                                        Rat ab_sq[3], ac_sq[3];
                                        Rat e2(0.);
                                        for (int d = 0; d < 3; ++d) {
                                            const Rat ab = pos[T.v[1]][d] - pos[T.v[0]][d];
                                            const Rat ac = pos[T.v[2]][d] - pos[T.v[0]][d];
                                            ab_sq[d] = ab * ab;
                                            ac_sq[d] = ac * ac;
                                            e2 = e2 + ab_sq[d] + ac_sq[d];
                                        }
                                        T.edge2 = e2;
                                        for (int d = 0; d < 3; ++d) {
                                            const int u1 = (d + 1) % 3, u2 = (d + 2) % 3;
                                            T.edge2_2d[d] = ab_sq[u1] + ab_sq[u2] + ac_sq[u1] + ac_sq[u2];
                                        }
                                    }
                                    if (T.n0_sq->get_sign() <= 0) {
                                        ok = false;
                                        break;
                                    }
                                    const ExactPoint& tn0 = *T.n0;
                                    int dom_q = 0;
                                    if (abs(tn0[1]) > abs(tn0[dom_q])) dom_q = 1;
                                    if (abs(tn0[2]) > abs(tn0[dom_q])) dom_q = 2;
                                    const ExactPoint n1 = cross3(A, B, C);
                                    if (n1[dom_q].get_sign() != tn0[dom_q].get_sign()) {
                                        ok = false;
                                        break;
                                    }
                                    {
                                        const int u1 = (dom_q + 1) % 3, u2 = (dom_q + 2) % 3;
                                        const Rat rem2_2d = dr_sq[u1] + dr_sq[u2];
                                        if ((k64_r * rem2_2d * T.edge2_2d[dom_q]) >=
                                            tn0[dom_q] * tn0[dom_q]) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if (!ok) break;
                                    if ((k64_r * rem2 * (*T.edge2)) >= (*T.n0_sq)) {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if (!ok) continue;
                            occupied.erase(pos[id]);
                            pos[id] = std::move(y);
                            pos_d[id] = dy;
                            ++pos_ver[id];
                            occupied.emplace(pos[id], id);
                            rounded.insert(id);
                            changed.emplace_back(id, dy);
                            break;
                        }
                    }
                }
            }
        }

        if (!rounded.empty()) {
            for (auto& mp : made) {
                for (const uint32_t x : mp.v) {
                    if (rounded.count(x)) {
                        mp.affine_tag = next_affine_tag++;
                        break;
                    }
                }
            }
            for (const uint32_t id : around) {
                if (!polys[id].alive) continue;
                for (const uint32_t x : polys[id].v) {
                    if (rounded.count(R(x))) {
                        polys[id].affine_tag = next_affine_tag++;
                        break;
                    }
                }
            }
        }
        // after rounding: put any rounded vertex that landed strictly inside another edge into it,
        // and cut any polygon that gained a corner past three
        for (int pass = 0; pass < 4; ++pass) {
            if (rounded.empty() || insert_on_edges(true) == 0) break;
            split_poly_set(rounded);
        }

        // Exact local Hertel-Mehlhorn convex coplanar merging: fuse adjacent coplanar polygons of
        // the same sheet and region whose union is convex (and drop collinear degree-2 vertices
        // held by no other polygon), preventing polygon fragmentation across rem cuts and reverse
        // un-bending while preserving exact geometry and topology.
        if (!made.empty()) {
            auto edge_key = [](const uint32_t a, const uint32_t b) {
                return std::make_pair(std::min(a, b), std::max(a, b));
            };
            std::set<std::pair<uint32_t, uint32_t>> made_edges;
            for (const auto& m : made) {
                for (size_t i = 0; i < m.v.size(); ++i) {
                    made_edges.insert(edge_key(m.v[i], m.v[(i + 1) % m.v.size()]));
                }
            }
            std::vector<NewPoly> pool = std::move(made);
            made.clear();
            for (const uint32_t id : around) {
                if (!polys[id].alive || polys[id].v.size() < 3) continue;
                bool shares = false;
                const auto& pv = polys[id].v;
                for (size_t i = 0; i < pv.size() && !shares; ++i) {
                    if (made_edges.count(edge_key(pv[i], pv[(i + 1) % pv.size()]))) shares = true;
                }
                if (shares) {
                    polys[id].alive = false;
                    pool.push_back(
                        NewPoly{polys[id].v, polys[id].sheet, polys[id].region, polys[id].affine_tag});
                }
            }
            const auto external_holds_edge = [&](const uint32_t u, const uint32_t w) {
                const Eigen::Vector3d& du = pos_d[u];
                auto ka = key(du - grid_pad(du)), kb = key(du + grid_pad(du));
                for (int d = 0; d < 3; ++d) {
                    ka[d] = std::max(ka[d], k_lo[d]);
                    kb[d] = std::min(kb[d], k_hi[d]);
                }
                const auto want = edge_key(u, w);
                for (int64_t x = ka[0]; x <= kb[0]; ++x) {
                    for (int64_t y = ka[1]; y <= kb[1]; ++y) {
                        for (int64_t z = ka[2]; z <= kb[2]; ++z) {
                            const auto it = grid.find({{x, y, z}});
                            if (it == grid.end()) continue;
                            auto& bucket = it->second;
                            size_t dead = 0;
                            for (const uint32_t id : bucket) dead += !polys[id].alive;
                            if (2 * dead > bucket.size()) {
                                bucket.erase(
                                    std::remove_if(
                                        bucket.begin(),
                                        bucket.end(),
                                        [&](const uint32_t id) { return !polys[id].alive; }),
                                    bucket.end());
                            }
                            for (const uint32_t id : bucket) {
                                if (!polys[id].alive) continue;
                                if (!boxes_meet({polys[id].lo, polys[id].hi}, {du, du})) continue;
                                const auto& pv = polys[id].v;
                                for (size_t i = 0; i < pv.size(); ++i) {
                                    if (edge_key(pv[i], pv[(i + 1) % pv.size()]) == want) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                return false;
            };
            std::unordered_map<uint32_t, int> pool_v_count;
            for (const auto& mp : pool) {
                if (mp.v.size() < 3) continue;
                for (const uint32_t x : mp.v) ++pool_v_count[x];
            }
            const auto external_holds_vert = [&](const uint32_t u) {
                if (pool_v_count[u] > 1) return true;
                const Eigen::Vector3d& du = pos_d[u];
                auto ka = key(du - grid_pad(du)), kb = key(du + grid_pad(du));
                for (int d = 0; d < 3; ++d) {
                    ka[d] = std::max(ka[d], k_lo[d]);
                    kb[d] = std::min(kb[d], k_hi[d]);
                }
                for (int64_t x = ka[0]; x <= kb[0]; ++x) {
                    for (int64_t y = ka[1]; y <= kb[1]; ++y) {
                        for (int64_t z = ka[2]; z <= kb[2]; ++z) {
                            const auto it = grid.find({{x, y, z}});
                            if (it == grid.end()) continue;
                            auto& bucket = it->second;
                            size_t dead = 0;
                            for (const uint32_t id : bucket) dead += !polys[id].alive;
                            if (2 * dead > bucket.size()) {
                                bucket.erase(
                                    std::remove_if(
                                        bucket.begin(),
                                        bucket.end(),
                                        [&](const uint32_t id) { return !polys[id].alive; }),
                                    bucket.end());
                            }
                            for (const uint32_t id : bucket) {
                                if (!polys[id].alive) continue;
                                if (!boxes_meet({polys[id].lo, polys[id].hi}, {du, du})) continue;
                                for (const uint32_t vx : polys[id].v) {
                                    if (vx == u) return true;
                                }
                            }
                        }
                    }
                }
                return false;
            };
            constexpr double eps_m = std::numeric_limits<double>::epsilon();
            std::vector<uint32_t> pver(pool.size(), 0);
            std::set<std::tuple<size_t, uint32_t, size_t, uint32_t>> tried_merge;
            bool merged_any = true;
            while (merged_any) {
                merged_any = false;
                std::vector<char> busy(pool.size(), 0);
                std::map<std::pair<uint32_t, uint32_t>, std::vector<std::tuple<size_t, size_t, bool>>>
                    edge_inc;
                for (size_t pi = 0; pi < pool.size(); ++pi) {
                    const auto& pv = pool[pi].v;
                    if (pv.size() < 3) continue;
                    for (size_t i = 0; i < pv.size(); ++i) {
                        const uint32_t a = pv[i], b = pv[(i + 1) % pv.size()];
                        edge_inc[edge_key(a, b)].emplace_back(pi, i, a < b);
                    }
                }
                for (const auto& [ek, inc] : edge_inc) {
                    if (inc.size() != 2) continue;
                    auto [p, ip, dir_p] = inc[0];
                    auto [q, iq, dir_q] = inc[1];
                    if (p == q || dir_p == dir_q || busy[p] || busy[q]) continue;
                    if (p > q) {
                        std::swap(p, q);
                        std::swap(ip, iq);
                        std::swap(dir_p, dir_q);
                    }
                    if (pool[p].sheet != pool[q].sheet || pool[p].region != pool[q].region ||
                        (forward && pool[p].affine_tag != pool[q].affine_tag)) {
                        continue;
                    }
                    const auto& vp = pool[p].v;
                    const auto& vq = pool[q].v;
                    if (vp.size() < 3 || vq.size() < 3) continue;
                    if (vp.size() + vq.size() - 2 > 24) continue;
                    if (!tried_merge.emplace(p, pver[p], q, pver[q]).second) continue;
                    const uint32_t a = vp[ip], b = vp[(ip + 1) % vp.size()];
                    if (!(vq[iq] == b && vq[(iq + 1) % vq.size()] == a)) continue;
                    // Share only vertices a and b
                    bool extra_shared = false;
                    for (const uint32_t x : vp) {
                        if (x == a || x == b) continue;
                        for (const uint32_t y : vq) {
                            if (x == y) {
                                extra_shared = true;
                                break;
                            }
                        }
                        if (extra_shared) break;
                    }
                    if (extra_shared) continue;

                    // Fast double coplanarity & convexity filter before exact GMP checks
                    Eigen::Vector3d dNp = Eigen::Vector3d::Zero();
                    for (size_t i = 0; i < vp.size(); ++i) {
                        const Eigen::Vector3d& P0 = pos_d[vp[i]];
                        const Eigen::Vector3d& P1 = pos_d[vp[(i + 1) % vp.size()]];
                        dNp += P0.cross(P1);
                    }
                    const double dNp_n = dNp.norm();
                    if (dNp_n > 1e-200) {
                        int d_dom = 0;
                        if (std::abs(dNp[1]) > std::abs(dNp[d_dom])) d_dom = 1;
                        if (std::abs(dNp[2]) > std::abs(dNp[d_dom])) d_dom = 2;
                        const double d_sn = dNp[d_dom] >= 0.0 ? 1.0 : -1.0;
                        const int du1 = (d_dom + 1) % 3, du2 = (d_dom + 2) % 3;
                        const Eigen::Vector3d& dA0 = pos_d[vp[0]];
                        bool d_ok = true;
                        for (const uint32_t x : vq) {
                            const Eigen::Vector3d& dx = pos_d[x];
                            const double M = std::max(dA0.cwiseAbs().maxCoeff(), dx.cwiseAbs().maxCoeff());
                            const double dxn = (dx - dA0).norm();
                            const double tol = 64.0 * eps_m * (dNp_n * dxn + M * dNp_n + M * dxn) + 1e-280;
                            if (std::abs((dx - dA0).dot(dNp)) > tol) {
                                d_ok = false;
                                break;
                            }
                        }
                        if (!d_ok) continue;
                        // Check the two splice corners in doubles first
                        const auto d_turn_ok = [&](const uint32_t ua, const uint32_t ub, const uint32_t uc) {
                            const Eigen::Vector3d &PA = pos_d[ua], &PB = pos_d[ub], &PC = pos_d[uc];
                            const double ux = PB[du1] - PA[du1], uy = PB[du2] - PA[du2];
                            const double vx = PC[du1] - PA[du1], vy = PC[du2] - PA[du2];
                            const double cr = d_sn * (ux * vy - uy * vx);
                            const double M = std::max({
                                PA.cwiseAbs().maxCoeff(),
                                PB.cwiseAbs().maxCoeff(),
                                PC.cwiseAbs().maxCoeff()});
                            const double un = std::hypot(ux, uy), vn = std::hypot(vx, vy);
                            const double tol = 64.0 * eps_m * (un * vn + M * (un + vn)) + 1e-280;
                            return cr >= -tol;
                        };
                        const uint32_t p_prev = vp[(ip + vp.size() - 1) % vp.size()];
                        const uint32_t p_next = vp[(ip + 2) % vp.size()];
                        const uint32_t q_prev = vq[(iq + vq.size() - 1) % vq.size()];
                        const uint32_t q_next = vq[(iq + 2) % vq.size()];
                        if (!d_turn_ok(p_prev, a, q_next) || !d_turn_ok(q_prev, b, p_next)) {
                            continue;
                        }
                    }

                    // Find 3 non-collinear corners of vp
                    const uint32_t A0 = vp[0], A1 = vp[1];
                    uint32_t A2 = A0;
                    for (size_t k2 = 2; k2 < vp.size(); ++k2) {
                        if (!collinear(pos[A0], pos[A1], pos[vp[k2]])) {
                            A2 = vp[k2];
                            break;
                        }
                    }
                    if (A2 == A0) continue;
                    if (external_holds_edge(a, b)) continue;
                    bool coplanar = true;
                    for (const uint32_t x : vq) {
                        if (x == A0 || x == A1 || x == A2) continue;
                        if (is_non_coplanar_4(A0, A1, A2, x)) {
                            coplanar = false;
                            break;
                        }
                    }
                    for (const uint32_t x : vp) {
                        if (!coplanar) break;
                        if (x == A0 || x == A1 || x == A2) continue;
                        if (is_non_coplanar_4(A0, A1, A2, x)) {
                            coplanar = false;
                            break;
                        }
                    }
                    if (!coplanar) continue;

                    // Dominant projection plane of vp's Newell normal (filtered, exact fallback)
                    double dNp_err = 0.0;
                    for (size_t i = 0; i < vp.size(); ++i) {
                        const Eigen::Vector3d& P0 = pos_d[vp[i]];
                        const Eigen::Vector3d& P1 = pos_d[vp[(i + 1) % vp.size()]];
                        const double M = std::max(P0.cwiseAbs().maxCoeff(), P1.cwiseAbs().maxCoeff());
                        dNp_err += 16.0 * eps_m * M * M +
                                   4.0 * eps_m * double(vp.size()) *
                                       P0.cross(P1).cwiseAbs().maxCoeff() +
                                   1e-290;
                    }
                    int dom = 0;
                    for (int d = 1; d < 3; ++d) {
                        if (std::abs(dNp[d]) > std::abs(dNp[dom])) dom = d;
                    }
                    int sn = 0;
                    double other_np = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        if (d != dom) other_np = std::max(other_np, std::abs(dNp[d]) + dNp_err);
                    }
                    if (std::abs(dNp[dom]) - dNp_err > other_np &&
                        std::abs(dNp[dom]) > 2.0 * dNp_err) {
                        sn = dNp[dom] > 0.0 ? 1 : -1;
                    } else {
                        Rat Np[3] = {Rat(0.), Rat(0.), Rat(0.)};
                        for (size_t i = 0; i < vp.size(); ++i) {
                            const QPoint& P0 = pos[vp[i]];
                            const QPoint& P1 = pos[vp[(i + 1) % vp.size()]];
                            Np[0] = Np[0] + (P0[1] * P1[2] - P0[2] * P1[1]);
                            Np[1] = Np[1] + (P0[2] * P1[0] - P0[0] * P1[2]);
                            Np[2] = Np[2] + (P0[0] * P1[1] - P0[1] * P1[0]);
                        }
                        dom = 0;
                        for (int d = 1; d < 3; ++d) {
                            if (abs(Np[d]) > abs(Np[dom])) dom = d;
                        }
                        sn = Np[dom].get_sign();
                    }
                    if (sn == 0) continue;
                    const int u1 = (dom + 1) % 3, u2 = (dom + 2) % 3;
                    double dAq = 0.0, dAq_err = 0.0;
                    for (size_t i = 0; i < vq.size(); ++i) {
                        const Eigen::Vector3d& Q0 = pos_d[vq[i]];
                        const Eigen::Vector3d& Q1 = pos_d[vq[(i + 1) % vq.size()]];
                        const double cr = Q0[u1] * Q1[u2] - Q0[u2] * Q1[u1];
                        dAq += cr;
                        const double M = std::max(Q0.cwiseAbs().maxCoeff(), Q1.cwiseAbs().maxCoeff());
                        dAq_err +=
                            16.0 * eps_m * M * M + 4.0 * eps_m * double(vq.size()) * std::abs(cr) + 1e-290;
                    }
                    int aq_sn = 0;
                    if (std::abs(dAq) > 2.0 * dAq_err) {
                        aq_sn = dAq > 0.0 ? 1 : -1;
                    } else {
                        Rat Aq(0.);
                        for (size_t i = 0; i < vq.size(); ++i) {
                            const QPoint& Q0 = pos[vq[i]];
                            const QPoint& Q1 = pos[vq[(i + 1) % vq.size()]];
                            Aq = Aq + (Q0[u1] * Q1[u2] - Q0[u2] * Q1[u1]);
                        }
                        aq_sn = Aq.get_sign();
                    }
                    if (aq_sn != sn) continue;

                    std::vector<uint32_t> L;
                    L.reserve(vp.size() + vq.size() - 2);
                    L.push_back(a);
                    for (size_t step_q = 2; step_q <= vq.size(); ++step_q) {
                        L.push_back(vq[(iq + step_q) % vq.size()]);
                    }
                    for (size_t step_p = 2; step_p < vp.size(); ++step_p) {
                        L.push_back(vp[(ip + step_p) % vp.size()]);
                    }
                    const auto turn2d = [&](const uint32_t u_a,
                                            const uint32_t u_b,
                                            const uint32_t u_c) {
                        const Eigen::Vector3d &dA = pos_d[u_a], &dB = pos_d[u_b], &dC = pos_d[u_c];
                        const double ux = dB[u1] - dA[u1], uy = dB[u2] - dA[u2];
                        const double vx = dC[u1] - dA[u1], vy = dC[u2] - dA[u2];
                        const double cr = double(sn) * (ux * vy - uy * vx);
                        const double M = std::max({
                            dA.cwiseAbs().maxCoeff(),
                            dB.cwiseAbs().maxCoeff(),
                            dC.cwiseAbs().maxCoeff()});
                        const double un = std::hypot(ux, uy), vn = std::hypot(vx, vy);
                        const double tol = 32.0 * eps_m * (un * vn + M * (un + vn)) + 1e-285;
                        if (cr > tol) return 1;
                        if (cr < -tol) return -1;
                        const QPoint &PA = pos[u_a], &PB = pos[u_b], &PC = pos[u_c];
                        return sn * ((PB[u1] - PA[u1]) * (PC[u2] - PA[u2]) -
                                     (PB[u2] - PA[u2]) * (PC[u1] - PA[u1]))
                                        .get_sign();
                    };
                    bool convex_ok = true;
                    size_t pos_turns = 0;
                    for (size_t r = 0; r < L.size(); ++r) {
                        const int tr = turn2d(
                            L[(r + L.size() - 1) % L.size()], L[r], L[(r + 1) % L.size()]);
                        if (tr < 0) {
                            convex_ok = false;
                            break;
                        }
                        if (tr > 0) ++pos_turns;
                    }
                    if (!convex_ok || pos_turns < 3) continue;

                    pool[q].v.clear();
                    --pool_v_count[a];
                    --pool_v_count[b];
                    // Drop collinear degree-2 endpoints a or b if held by no other polygon
                    for (const uint32_t end_v : {a, b}) {
                        if (L.size() <= 3) break;
                        const auto it_e = std::find(L.begin(), L.end(), end_v);
                        if (it_e == L.end()) continue;
                        const size_t idx = size_t(it_e - L.begin());
                        if (turn2d(
                                L[(idx + L.size() - 1) % L.size()],
                                L[idx],
                                L[(idx + 1) % L.size()]) == 0 &&
                            !external_holds_vert(end_v)) {
                            L.erase(it_e);
                            --pool_v_count[end_v];
                        }
                    }
                    pool[p].v = std::move(L);
                    ++pver[p];
                    busy[p] = 1;
                    busy[q] = 1;
                    merged_any = true;
                }
            }
            for (auto& mp : pool) {
                if (mp.v.size() >= 3) made.push_back(std::move(mp));
            }
        }
        for (auto& m : made) {
            Poly P;
            P.v = std::move(m.v);
            P.sheet = m.sheet;
            P.region = m.region;
            P.affine_tag = m.affine_tag;
            polys.push_back(std::move(P));
            insert(uint32_t(polys.size() - 1));
        }
    }
    // the output: convex polygons triangulated on their corners alone (triangulate_convex: no
    // Steiner vertex, no flat triangle, no corner inside a diagonal)
    VolumeSurfaceMesh out;
    std::unordered_map<uint32_t, uint32_t> new_id;
    std::vector<ExactPoint> out_pos;
    const auto vid = [&](const uint32_t v) {
        const auto [it, fresh] = new_id.emplace(v, uint32_t(out_pos.size()));
        if (fresh) out_pos.push_back(pos[v]);
        return it->second;
    };
    for (size_t pi_out = 0; pi_out < polys.size(); ++pi_out) {
        const Poly& P = polys[pi_out];
        if (!P.alive || P.v.size() < 3) continue;
        ++st.polygons_out;
        if (P.v.size() == 3) {
            // a flat triangle (its corners on one line) has no area: not one of the output's
            if (!collinear(pos[P.v[0]], pos[P.v[1]], pos[P.v[2]])) {
                out.triangles.push_back({{{vid(P.v[0]), vid(P.v[1]), vid(P.v[2])}}, P.sheet, P.region});
            }
            continue;
        }
        ++st.polygons_out_large;
        for (const auto& t : triangulate_convex(P.v, pos)) {
            out.triangles.push_back({{{vid(t[0]), vid(t[1]), vid(t[2])}}, P.sheet, P.region});
        }
    }
    constexpr int kBaseTail = 1;
    std::vector<ExactPoint> rem = out_pos;
    std::vector<ExactPoint> emit_pos(out_pos.size());
    out.vertices.resize(out_pos.size());
    const auto has_rem = [](const ExactPoint& r) {
        return r[0].get_sign() != 0 || r[1].get_sign() != 0 || r[2].get_sign() != 0;
    };
    const auto extend_tail = [&](const size_t u, const int count) {
        VolumePoint& p = out.vertices[u];
        ExactPoint& r = rem[u];
        for (int t = 0; t < count && has_rem(r); ++t) {
            const Eigen::Vector3d term = to_d(r);
            if ((term.array() == 0.0).all()) break;
            p.tail.push_back(term);
            for (int d = 0; d < 3; ++d) {
                const Rat qterm(term[d]);
                r[d] = r[d] - qterm;
                emit_pos[u][d] = emit_pos[u][d] + qterm;
            }
        }
    };
    for (size_t u = 0; u < out_pos.size(); ++u) {
        out.vertices[u].position = to_d(rem[u]);
        for (int d = 0; d < 3; ++d) {
            const Rat q0(out.vertices[u].position[d]);
            emit_pos[u][d] = q0;
            rem[u][d] = rem[u][d] - q0;
        }
        extend_tail(u, kBaseTail);
    }
    // Stage 1: ensure emitted expansions never collide on distinct vertices and keep every sliver
    // triangle's truncation residual well below its altitude (|rem| < h_T / 8) and oriented.
    // Stage 2: certify via exact BVH intersection testing on `emit_pos` that truncation introduces
    // zero self-intersections or spurious sheet crossings, escalating tails locally where needed.
    {
        const auto cross_out = [](const ExactPoint& a, const ExactPoint& b, const ExactPoint& c) {
            Rat ab[3], ac[3];
            for (int d = 0; d < 3; ++d) {
                ab[d] = b[d] - a[d];
                ac[d] = c[d] - a[d];
            }
            return ExactPoint{{
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0]}};
        };
        constexpr double eps_out = std::numeric_limits<double>::epsilon();
        const Rat k64(64.);
        for (int pass = 0; pass < 8; ++pass) {
            std::set<size_t> need_more;
            std::unordered_map<QPoint, size_t, QPointHash, QPointEq> seen_emit;
            seen_emit.reserve(emit_pos.size());
            for (size_t u = 0; u < emit_pos.size(); ++u) {
                const auto [it, fresh] = seen_emit.emplace(emit_pos[u], u);
                if (!fresh) {
                    if (has_rem(rem[u])) need_more.insert(u);
                    if (has_rem(rem[it->second])) need_more.insert(it->second);
                }
            }
            for (const auto& T : out.triangles) {
                const size_t a = T.v[0], b = T.v[1], c = T.v[2];
                if (!has_rem(rem[a]) && !has_rem(rem[b]) && !has_rem(rem[c])) continue;
                const Eigen::Vector3d& da = out.vertices[a].position;
                const Eigen::Vector3d& db = out.vertices[b].position;
                const Eigen::Vector3d& dc = out.vertices[c].position;
                const Eigen::Vector3d e1 = db - da, e2 = dc - da;
                const double e1n = e1.norm(), e2n = e2.norm();
                const double M = std::max({
                    da.cwiseAbs().maxCoeff(),
                    db.cwiseAbs().maxCoeff(),
                    dc.cwiseAbs().maxCoeff()});
                double rem_max_d = 0.0;
                for (const size_t u : {a, b, c}) {
                    rem_max_d = std::max(
                        rem_max_d,
                        std::abs(rem[u][0].to_double()) +
                            std::abs(rem[u][1].to_double()) +
                            std::abs(rem[u][2].to_double()));
                }
                const double cerr =
                    64 * eps_out * (e1n * e2n + M * (e1n + e2n)) +
                    16.0 * rem_max_d * (e1n + e2n + 1e-300) + 1e-290;
                const Eigen::Vector3d dcr = e1.cross(e2);
                int dom_d = 0;
                if (std::abs(dcr[1]) > std::abs(dcr[dom_d])) dom_d = 1;
                if (std::abs(dcr[2]) > std::abs(dcr[dom_d])) dom_d = 2;
                if (std::abs(dcr[dom_d]) > cerr) continue;

                const ExactPoint n0 = cross_out(out_pos[a], out_pos[b], out_pos[c]);
                const ExactPoint n1 = cross_out(emit_pos[a], emit_pos[b], emit_pos[c]);
                int dom_q = 0;
                if (abs(n0[1]) > abs(n0[dom_q])) dom_q = 1;
                if (abs(n0[2]) > abs(n0[dom_q])) dom_q = 2;
                bool bad = (n0[dom_q].get_sign() != 0) &&
                           (n1[dom_q].get_sign() != n0[dom_q].get_sign());
                if (!bad && n0[dom_q].get_sign() != 0) {
                    const Rat n0_sq = n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2];
                    Rat ab_sq[3], ac_sq[3], edge2(0.);
                    for (int d = 0; d < 3; ++d) {
                        const Rat ab = out_pos[b][d] - out_pos[a][d];
                        const Rat ac = out_pos[c][d] - out_pos[a][d];
                        ab_sq[d] = ab * ab;
                        ac_sq[d] = ac * ac;
                        edge2 = edge2 + ab_sq[d] + ac_sq[d];
                    }
                    Rat rem_sq[3][3];
                    Rat rem2(0.);
                    const std::array<size_t, 3> tv = {{a, b, c}};
                    for (int vi = 0; vi < 3; ++vi) {
                        const size_t u = tv[vi];
                        Rat r2(0.);
                        for (int d = 0; d < 3; ++d) {
                            rem_sq[vi][d] = rem[u][d] * rem[u][d];
                            r2 = r2 + rem_sq[vi][d];
                        }
                        if (r2 > rem2) rem2 = r2;
                    }
                    bad = (k64 * rem2 * edge2) >= n0_sq;
                    if (!bad) {
                        const int u1 = (dom_q + 1) % 3, u2 = (dom_q + 2) % 3;
                        const Rat e2_2d = ab_sq[u1] + ab_sq[u2] + ac_sq[u1] + ac_sq[u2];
                        Rat r2_2d(0.);
                        for (int vi = 0; vi < 3; ++vi) {
                            const Rat rv = rem_sq[vi][u1] + rem_sq[vi][u2];
                            if (rv > r2_2d) r2_2d = rv;
                        }
                        bad = (k64 * r2_2d * e2_2d) >= n0[dom_q] * n0[dom_q];
                    }
                }
                if (bad) {
                    for (const size_t u : {a, b, c}) {
                        if (has_rem(rem[u])) need_more.insert(u);
                    }
                }
            }
            if (need_more.empty()) break;
            size_t extended = 0;
            for (const size_t u : need_more) {
                const size_t before_t = out.vertices[u].tail.size();
                extend_tail(u, 3);
                extended += (out.vertices[u].tail.size() > before_t);
            }
            if (extended == 0) break;
        }

        if (out.triangles.size() >= 2) {
            const size_t nv = out.vertices.size();
            std::vector<CertDP> D1_em(nv), D2_em(nv, {{0.0, 0.0, 0.0}});
            std::vector<double> E2_em(nv, 0.0), err_u(nv, 0.0);
            const auto sync_dd = [&](const size_t u) {
                const VolumePoint& vp = out.vertices[u];
                D1_em[u] = {{vp.position[0], vp.position[1], vp.position[2]}};
                if (!vp.tail.empty()) {
                    D2_em[u] = {{vp.tail[0][0], vp.tail[0][1], vp.tail[0][2]}};
                    err_u[u] = 2.02 * vp.tail[0].cwiseAbs().maxCoeff() + 1e-308;
                    if (vp.tail.size() >= 2) {
                        const double t1 = vp.tail[1].cwiseAbs().maxCoeff();
                        E2_em[u] = 2.02 * t1 + 1e-308;
                    } else {
                        E2_em[u] = 0.0;
                    }
                } else {
                    D2_em[u] = {{0.0, 0.0, 0.0}};
                    E2_em[u] = 0.0;
                    err_u[u] = 0.0;
                }
            };
            for (size_t u = 0; u < nv; ++u) sync_dd(u);
            std::vector<std::pair<CertDP, CertDP>> B_em(out.triangles.size());
            std::vector<double> tri_err(out.triangles.size(), 0.0);
            std::vector<std::vector<uint32_t>> v_tris(nv);
            for (uint32_t ti = 0; ti < uint32_t(out.triangles.size()); ++ti) {
                const auto& tv = out.triangles[ti].v;
                CertDP lo = D1_em[tv[0]], hi = lo;
                double e_ti = 0.0, m_ti = 0.0;
                for (const uint32_t v : tv) {
                    v_tris[v].push_back(ti);
                    e_ti = std::max(e_ti, err_u[v]);
                    for (int d = 0; d < 3; ++d) {
                        lo[d] = std::min(lo[d], D1_em[v][d]);
                        hi[d] = std::max(hi[d], D1_em[v][d]);
                        m_ti = std::max(m_ti, std::abs(D1_em[v][d]));
                    }
                }
                tri_err[ti] = e_ti;
                const double pad_ti = 2.0 * e_ti + 4.0 * kCertU * m_ti + 1e-308;
                for (int d = 0; d < 3; ++d) {
                    lo[d] -= pad_ti;
                    hi[d] += pad_ti;
                }
                B_em[ti] = {lo, hi};
            }
            CertBvh bvh_em;
            bvh_em.build(B_em);
            const auto x_em = [&](const uint32_t u) -> const QPoint& { return emit_pos[u]; };
            const auto d_em = [&](const uint32_t u) -> const CertDP& { return D1_em[u]; };

            std::vector<uint32_t> dirty_tris;
            std::vector<char> is_dirty(out.triangles.size(), 0);
            for (int pass = 0; pass < 12; ++pass) {
                std::set<size_t> need_more;
                const auto flag_pair = [&](const uint32_t a, const uint32_t b) {
                    const double err_ab = std::max(tri_err[a], tri_err[b]);
                    if (!cert_triangles_meet(
                            out.triangles[a].v,
                            out.triangles[b].v,
                            x_em,
                            d_em,
                            err_ab,
                            &D1_em,
                            &D2_em,
                            &E2_em)) {
                        return;
                    }
                    for (const uint32_t u : out.triangles[a].v) {
                        if (has_rem(rem[u])) need_more.insert(u);
                    }
                    for (const uint32_t u : out.triangles[b].v) {
                        if (has_rem(rem[u])) need_more.insert(u);
                    }
                };
                if (pass == 0) {
                    bvh_em.self_pairs(B_em, flag_pair);
                } else {
                    for (const uint32_t ta : dirty_tris) {
                        bvh_em.query(B_em, B_em[ta].first, B_em[ta].second, [&](const uint32_t tb) {
                            if (ta == tb) return true;
                            if (is_dirty[tb] && tb < ta) return true;
                            flag_pair(std::min(ta, tb), std::max(ta, tb));
                            return true;
                        });
                    }
                    for (const uint32_t ta : dirty_tris) is_dirty[ta] = 0;
                    dirty_tris.clear();
                }
                if (need_more.empty()) break;
                size_t extended = 0;
                for (const size_t u : need_more) {
                    const size_t before_t = out.vertices[u].tail.size();
                    extend_tail(u, 3);
                    if (out.vertices[u].tail.size() > before_t) {
                        ++extended;
                        sync_dd(u);
                        for (const uint32_t ti : v_tris[u]) {
                            if (!is_dirty[ti]) {
                                is_dirty[ti] = 1;
                                dirty_tris.push_back(ti);
                            }
                        }
                    }
                }
                if (extended == 0 || dirty_tris.empty()) break;
            }
        }

        // Any pair separated below IEEE-754 subnormal minimum (~5e-324) has identical finite
        // double expansions: merge them so no duplicate vertex or zero-area needle is emitted.
        std::unordered_map<QPoint, uint32_t, QPointHash, QPointEq> final_canon;
        final_canon.reserve(emit_pos.size());
        std::vector<uint32_t> out_rep(emit_pos.size(), 0);
        uint32_t n_unique = 0;
        for (size_t u = 0; u < emit_pos.size(); ++u) {
            const auto [it, fresh] = final_canon.emplace(emit_pos[u], n_unique);
            if (fresh) ++n_unique;
            out_rep[u] = it->second;
        }
        if (n_unique != out.vertices.size()) {
            std::vector<VolumePoint> unique_verts(n_unique);
            std::vector<ExactPoint> unique_emit(n_unique);
            std::vector<char> placed_u(n_unique, 0);
            for (size_t u = 0; u < emit_pos.size(); ++u) {
                const uint32_t r = out_rep[u];
                if (!placed_u[r]) {
                    placed_u[r] = 1;
                    unique_verts[r] = std::move(out.vertices[u]);
                    unique_emit[r] = std::move(emit_pos[u]);
                }
            }
            out.vertices = std::move(unique_verts);
            std::vector<VolumeSurfaceMesh::Triangle> kept_tris;
            kept_tris.reserve(out.triangles.size());
            for (auto& T : out.triangles) {
                const uint32_t a = out_rep[T.v[0]], b = out_rep[T.v[1]], c = out_rep[T.v[2]];
                if (a == b || b == c || c == a) continue;
                if (collinear(unique_emit[a], unique_emit[b], unique_emit[c])) continue;
                T.v = {{a, b, c}};
                kept_tris.push_back(T);
            }
            out.triangles = std::move(kept_tris);
        }
    }
    for (const auto& p : out.vertices) st.tailed += !p.tail.empty();
    st.vertices_out = out.vertices.size();
    st.triangles_out = out.triangles.size();
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (stats_out) *stats_out = st;
    return out;
}

} // namespace wmtk::components::tracking
