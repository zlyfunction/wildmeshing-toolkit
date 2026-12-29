#include "volume_io.hpp"
#include "volume_geometry.hpp"

#include <wmtk/io/mesh_io.hpp>
#include <wmtk/io/tagged_mesh_data.hpp>
#include <wmtk/utils/Logger.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace wmtk::components::tracking {

MeshData read_tet_mesh(const std::string& path)
{
    // io::read_mesh reads the layout io::write_mesh writes -- every cell once, in a block per
    // set of physical groups, its element tag its row -- as well as the older one that lists a
    // tet once per group.
    try {
        return io::read_mesh(path);
    } catch (const std::exception& e) {
        log_and_throw_error("Could not read {}: {}", path, e.what());
    }
}

TetMeshData tet_mesh_data(const MeshData& msh)
{
    TetMeshData m;
    for (Eigen::Index i = 0; i < msh.V.rows(); ++i) {
        m.vertices.emplace_back(msh.V.row(i).transpose());
    }
    const auto block = msh.cells.find(CellType::Tetrahedron);
    if (block == msh.cells.end() || block->second.connectivity.rows() == 0) {
        log_and_throw_error("volume tracking: the mesh holds no tets");
    }
    const auto& T = block->second.connectivity;
    if (T.cols() != 4) log_and_throw_error("volume tracking: the mesh's tets have not 4 corners");
    for (Eigen::Index r = 0; r < T.rows(); ++r) {
        for (int k = 0; k < 4; ++k) {
            if (T(r, k) < 0 || T(r, k) >= msh.V.rows()) {
                log_and_throw_error("volume tracking: tet {} has a vertex the mesh has not", r);
            }
        }
    }
    // The physical groups that list each row: the columns of its `tags`.
    const auto tags = block->second.attributes.find("tags");
    DataMatrix<int64_t> member;
    std::vector<std::string> labels;
    if (tags != block->second.attributes.end()) {
        // The contract a tagged mesh keeps (io::read_cell_tags()): every tet the background or
        // a body's, never both. The groups themselves are read as they are.
        io::read_cell_tags(block->second, "volume tracking");
        member = tags->second.integers();
        labels = tags->second.labels;
        if (member.rows() != T.rows() || member.cols() != Eigen::Index(labels.size())) {
            log_and_throw_error("volume tracking: the tets' tags are not one row per tet");
        }
    }
    // A row per tet, as io::read_mesh gives them: it lists each tet of a file once already (the
    // older layout's copies of a tet, one per group, are one row), so a tet's id is its row.
    std::vector<std::set<std::string>> groups(size_t(T.rows()));
    for (Eigen::Index r = 0; r < T.rows(); ++r) {
        std::array<uint64_t, 4> t;
        for (int k = 0; k < 4; ++k) t[k] = uint64_t(T(r, k));
        m.tets.push_back(t);
        for (size_t j = 0; j < labels.size(); ++j) {
            if (member(r, Eigen::Index(j)) != 0) groups[size_t(r)].insert(labels[j]);
        }
    }
    std::map<std::set<std::string>, uint32_t> set_index;
    for (auto& g : groups) {
        const auto [it, fresh] = set_index.emplace(std::move(g), uint32_t(m.group_sets.size()));
        if (fresh) m.group_sets.push_back(it->first);
        m.groups.push_back(it->second);
    }
    return m;
}

TetMeshData read_tet_msh(const std::string& path)
{
    return tet_mesh_data(read_tet_mesh(path));
}

TetLocator::TetLocator(std::shared_ptr<const TetMeshData> mesh)
    : m_mesh(std::move(mesh))
{
    const TetMeshData& m = *m_mesh;
    if (m.tets.empty()) return;
    m_lo = m.vertices[m.tets[0][0]];
    Eigen::Vector3d hi = m_lo;
    double largest = 0;
    for (const auto& t : m.tets) {
        Eigen::Vector3d a = m.vertices[t[0]], b = a;
        for (int k = 1; k < 4; ++k) {
            a = a.cwiseMin(m.vertices[t[k]]);
            b = b.cwiseMax(m.vertices[t[k]]);
        }
        m_lo = m_lo.cwiseMin(a);
        hi = hi.cwiseMax(b);
        largest = std::max(largest, (b - a).norm());
    }
    // the farthest a point can be from a tet it is a rounding off (locate())
    m_eps = 1e-9 * largest;
    const double cells = std::max(1., std::cbrt(double(m.tets.size()) / 4));
    m_h = std::max((hi - m_lo).maxCoeff() / cells, 1e-300);
    for (int k = 0; k < 3; ++k) m_n[k] = std::max<int64_t>(1, int64_t((hi[k] - m_lo[k]) / m_h) + 1);
    m_cells.resize(size_t(m_n[0] * m_n[1] * m_n[2]));
    const auto cell = [&](const Eigen::Vector3d& p, int k) {
        return std::clamp<int64_t>(int64_t((p[k] - m_lo[k]) / m_h), 0, m_n[k] - 1);
    };
    for (size_t t = 0; t < m.tets.size(); ++t) {
        Eigen::Vector3d a = m.vertices[m.tets[t][0]], b = a;
        for (int k = 0; k < 3; ++k) {
            const auto& v = m.vertices[m.tets[t][k + 1]];
            a = a.cwiseMin(v);
            b = b.cwiseMax(v);
        }
        for (int64_t x = cell(a, 0); x <= cell(b, 0); ++x) {
            for (int64_t y = cell(a, 1); y <= cell(b, 1); ++y) {
                for (int64_t z = cell(a, 2); z <= cell(b, 2); ++z) {
                    m_cells[size_t((x * m_n[1] + y) * m_n[2] + z)].push_back(uint32_t(t));
                }
            }
        }
    }
}

std::pair<int64_t, Eigen::Vector4d> TetLocator::locate(const Eigen::Vector3d& p) const
{
    return locate(p, uint32_t(-1));
}

std::pair<int64_t, Eigen::Vector4d> TetLocator::locate(
    const Eigen::Vector3d& p,
    const uint32_t group) const
{
    if (!p.allFinite() || m_cells.empty()) return {-1, Eigen::Vector4d::Zero()};
    // The cells within a rounding of p: a tet holding p is in p's own, but one p is a rounding
    // off may be in the next -- or, for p just outside the mesh's box, in the one inside.
    int64_t lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        const double a = std::floor((p[k] - m_eps - m_lo[k]) / m_h);
        const double b = std::floor((p[k] + m_eps - m_lo[k]) / m_h);
        if (!(b >= 0 && a < double(m_n[k]))) return {-1, Eigen::Vector4d::Zero()};
        lo[k] = int64_t(std::max(a, 0.));
        hi[k] = int64_t(std::min(b, double(m_n[k] - 1)));
    }
    std::vector<uint32_t> candidates;
    for (int64_t x = lo[0]; x <= hi[0]; ++x) {
        for (int64_t y = lo[1]; y <= hi[1]; ++y) {
            for (int64_t z = lo[2]; z <= hi[2]; ++z) {
                const auto& c = m_cells[size_t((x * m_n[1] + y) * m_n[2] + z)];
                candidates.insert(candidates.end(), c.begin(), c.end());
            }
        }
    }
    if (lo[0] != hi[0] || lo[1] != hi[1] || lo[2] != hi[2]) {
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    }
    // Exact containment, as the volume map locates its points (volume::locate_in): the tets
    // holding p, else those it is out of by a rounding; of the group first, if given.
    const auto& V = m_mesh->vertices;
    std::vector<uint32_t> holding, within_rounding;
    for (const uint32_t t : candidates) {
        const auto& T = m_mesh->tets[t];
        Eigen::Vector3d tlo = V[T[0]], thi = tlo;
        for (int k = 1; k < 4; ++k) {
            tlo = tlo.cwiseMin(V[T[k]]);
            thi = thi.cwiseMax(V[T[k]]);
        }
        const double eps = 1e-9 * (thi - tlo).norm();
        if (((p.array() < tlo.array() - eps) || (p.array() > thi.array() + eps)).any()) continue;
        const auto o = volume::outside_of(p, V[T[0]], V[T[1]], V[T[2]], V[T[3]]);
        if (o.faces == 0) {
            holding.push_back(t);
        } else if (o.distance <= eps) {
            within_rounding.push_back(t);
        }
    }
    const auto coordinates = [&](const uint32_t t, const bool exact) {
        const auto& T = m_mesh->tets[t];
        Eigen::Vector4d b = exact ? volume::exact_barycentric(p, V[T[0]], V[T[1]], V[T[2]], V[T[3]])
                                  : volume::barycentric(p, V[T[0]], V[T[1]], V[T[2]], V[T[3]]);
        if (!exact && !(b.minCoeff() >= -1e-9 && b.maxCoeff() <= 1 + 1e-9)) {
            b = volume::exact_barycentric(p, V[T[0]], V[T[1]], V[T[2]], V[T[3]]);
        }
        return b;
    };
    const auto clamped = [](Eigen::Vector4d b) {
        b = b.cwiseMax(0.);
        return Eigen::Vector4d(b / b.sum());
    };
    for (const bool own : {true, false}) {
        for (const uint32_t t : holding) {
            if (own && m_mesh->groups[t] != group) continue;
            return {int64_t(t), clamped(coordinates(t, false))};
        }
        std::pair<int64_t, Eigen::Vector4d> best{-1, Eigen::Vector4d::Zero()};
        double best_min = -std::numeric_limits<double>::infinity();
        for (const uint32_t t : within_rounding) {
            if (own && m_mesh->groups[t] != group) continue;
            const Eigen::Vector4d b = coordinates(t, true);
            if (b.minCoeff() > best_min) {
                best_min = b.minCoeff();
                best = {int64_t(t), b};
            }
        }
        if (best.first >= 0) return {best.first, clamped(best.second)};
    }
    return {-1, Eigen::Vector4d::Zero()};
}

bool TetLocator::in_group(const Eigen::Vector3d& p, const uint32_t group) const
{
    const auto [t, b] = locate(p, group);
    return t >= 0 && m_mesh->groups[size_t(t)] == group;
}

std::vector<uint32_t> TetLocator::candidates_in_box(
    const Eigen::Vector3d& box_lo,
    const Eigen::Vector3d& box_hi) const
{
    std::vector<uint32_t> candidates;
    if (!box_lo.allFinite() || !box_hi.allFinite() || m_cells.empty()) return candidates;
    constexpr double inf = std::numeric_limits<double>::infinity();
    int64_t lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        const double a = std::floor((std::nextafter(box_lo[k] - m_eps, -inf) - m_lo[k]) / m_h);
        const double b = std::floor((std::nextafter(box_hi[k] + m_eps, inf) - m_lo[k]) / m_h);
        if (!(b >= 0 && a < double(m_n[k]))) return candidates;
        lo[k] = int64_t(std::max(a, 0.));
        hi[k] = int64_t(std::min(b, double(m_n[k] - 1)));
    }
    for (int64_t x = lo[0]; x <= hi[0]; ++x) {
        for (int64_t y = lo[1]; y <= hi[1]; ++y) {
            for (int64_t z = lo[2]; z <= hi[2]; ++z) {
                const auto& c = m_cells[size_t((x * m_n[1] + y) * m_n[2] + z)];
                candidates.insert(candidates.end(), c.begin(), c.end());
            }
        }
    }
    if (lo[0] != hi[0] || lo[1] != hi[1] || lo[2] != hi[2]) {
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    }
    return candidates;
}

std::pair<int64_t, std::array<wmtk::Rational, 4>> TetLocator::locate_exact(
    const Eigen::Vector3d& hint,
    const std::array<wmtk::Rational, 3>& x,
    const Eigen::Vector3d& search_pad,
    const uint32_t group,
    const bool own_only) const
{
    using Q = wmtk::Rational;
    const std::array<Q, 4> none = {{Q(0.), Q(0.), Q(0.), Q(0.)}};
    if (!hint.allFinite() || !search_pad.allFinite() || m_cells.empty()) return {-1, none};
    const Eigen::Vector3d px = volume::to_d(x);
    if (!px.allFinite()) return {-1, none};
    constexpr double inf = std::numeric_limits<double>::infinity();
    Eigen::Vector3d box_lo, box_hi;
    for (int d = 0; d < 3; ++d) {
        const double pad = std::max(0., search_pad[d]);
        box_lo[d] = std::nextafter(std::nextafter(std::min(hint[d], px[d]) - pad, -inf), -inf);
        box_hi[d] = std::nextafter(std::nextafter(std::max(hint[d], px[d]) + pad, inf), inf);
    }
    const std::vector<uint32_t> candidates = candidates_in_box(box_lo, box_hi);
    if (candidates.empty()) return {-1, none};
    const auto& V = m_mesh->vertices;
    for (const bool own : {true, false}) {
        if (own && group == uint32_t(-1)) continue;
        if (!own && own_only && group != uint32_t(-1)) break;
        for (const uint32_t t : candidates) {
            if (own && m_mesh->groups[t] != group) continue;
            const auto& T = m_mesh->tets[t];
            Eigen::Vector3d tlo = V[T[0]], thi = tlo;
            for (int k = 1; k < 4; ++k) {
                tlo = tlo.cwiseMin(V[T[k]]);
                thi = thi.cwiseMax(V[T[k]]);
            }
            if (((thi.array() < box_lo.array()) || (tlo.array() > box_hi.array())).any()) continue;
            const auto l = volume::q_barycentric(
                x,
                volume::to_q(V[T[0]]),
                volume::to_q(V[T[1]]),
                volume::to_q(V[T[2]]),
                volume::to_q(V[T[3]]));
            if (!l) continue;
            bool inside = true;
            for (const Q& c : *l) {
                if (c.get_sign() < 0) {
                    inside = false;
                    break;
                }
            }
            if (inside) return {int64_t(t), *l};
        }
    }
    return {-1, none};
}

std::pair<int64_t, Eigen::Vector4d> TetLocator::locate_within_ulp(
    const Eigen::Vector3d& p,
    const uint32_t group,
    std::array<wmtk::Rational, 4>* const exact_bary,
    const bool own_only) const
{
    using Q = wmtk::Rational;
    if (!p.allFinite() || m_cells.empty()) return {-1, Eigen::Vector4d::Zero()};
    constexpr double inf = std::numeric_limits<double>::infinity();
    Eigen::Vector3d dlo, dhi;
    volume::QPoint blo, bhi;
    const volume::QPoint pq = volume::to_q(p);
    for (int d = 0; d < 3; ++d) {
        const double prev = std::nextafter(p[d], -inf);
        const double next = std::nextafter(p[d], inf);
        dlo[d] = std::nextafter(prev, -inf);
        dhi[d] = std::nextafter(next, inf);
        // True per-coordinate rounding bound of p[d]: covers both IEEE-754 round-to-nearest
        // (<= 0.5 ulp on each side) and Rational::to_double() / mpq_get_d() truncation toward
        // zero (<= 1 ulp away from zero).
        blo[d] = p[d] > 0. ? (Q(prev) + pq[d]) / Q(2.) : Q(prev);
        bhi[d] = p[d] < 0. ? (pq[d] + Q(next)) / Q(2.) : Q(next);
    }
    const std::vector<uint32_t> candidates = candidates_in_box(dlo, dhi);
    if (candidates.empty()) return {-1, Eigen::Vector4d::Zero()};

    const auto& V = m_mesh->vertices;
    const auto dot_q = [](const volume::QPoint& u, const volume::QPoint& v) -> Q {
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    };
    const auto cross_q = [](const volume::QPoint& u, const volume::QPoint& v) -> volume::QPoint {
        return {{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}};
    };
    const auto sub_q = [](const volume::QPoint& u, const volume::QPoint& v) -> volume::QPoint {
        return {{u[0] - v[0], u[1] - v[1], u[2] - v[2]}};
    };
    const auto dist2_to_p = [&](const volume::QPoint& q) -> Q {
        const volume::QPoint e = sub_q(q, pq);
        return dot_q(e, e);
    };
    const auto in_box = [&](const volume::QPoint& q) -> bool {
        for (int d = 0; d < 3; ++d) {
            if (q[d] < blo[d] || q[d] > bhi[d]) return false;
        }
        return true;
    };

    constexpr int kFaces[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    constexpr int kEdges[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};

    for (const bool own : {true, false}) {
        if (own && group == uint32_t(-1)) continue;
        if (!own && own_only && group != uint32_t(-1)) break;
        int64_t best_t = -1;
        Eigen::Vector4d best_b = Eigen::Vector4d::Zero();
        std::array<Q, 4> best_exact = {{Q(0.), Q(0.), Q(0.), Q(0.)}};
        Q best_d2(0.);
        for (const uint32_t t : candidates) {
            if (own && m_mesh->groups[t] != group) continue;
            const auto& T = m_mesh->tets[t];
            Eigen::Vector3d tlo = V[T[0]], thi = tlo;
            for (int k = 1; k < 4; ++k) {
                tlo = tlo.cwiseMin(V[T[k]]);
                thi = thi.cwiseMax(V[T[k]]);
            }
            if (((thi.array() < dlo.array()) || (tlo.array() > dhi.array())).any()) continue;

            std::array<volume::QPoint, 4> vq;
            for (int k = 0; k < 4; ++k) vq[k] = volume::to_q(V[T[k]]);
            const Q vol = volume::qdet(vq[0], vq[1], vq[2], vq[3]);
            if (vol.get_sign() == 0) continue;
            const Q abs_vol = vol.get_sign() < 0 ? Q(0.) - vol : vol;

            // Half-space L_k(x) = a_k . x + c_k >= 0 for each face k, with L_k(vq[k]) = abs_vol.
            std::array<volume::QPoint, 4> ak;
            std::array<Q, 4> ck;
            bool separated = false;
            for (int k = 0; k < 4; ++k) {
                const auto& f0 = vq[kFaces[k][0]];
                const auto& f1 = vq[kFaces[k][1]];
                const auto& f2 = vq[kFaces[k][2]];
                volume::QPoint n = cross_q(sub_q(f1, f0), sub_q(f2, f0));
                Q c = Q(0.) - dot_q(n, f0);
                if ((dot_q(n, vq[k]) + c).get_sign() < 0) {
                    for (int d = 0; d < 3; ++d) n[d] = Q(0.) - n[d];
                    c = Q(0.) - c;
                }
                Q max_val = c;
                for (int d = 0; d < 3; ++d) {
                    max_val = max_val + n[d] * (n[d].get_sign() >= 0 ? bhi[d] : blo[d]);
                }
                if (max_val.get_sign() < 0) {
                    separated = true;
                    break;
                }
                ak[k] = n;
                ck[k] = c;
            }
            if (separated) continue;

            const auto in_tet = [&](const volume::QPoint& q) -> bool {
                for (int k = 0; k < 4; ++k) {
                    if ((dot_q(ak[k], q) + ck[k]).get_sign() < 0) return false;
                }
                return true;
            };

            bool found_q = false;
            volume::QPoint q_best;
            Q q_d2(0.);
            const auto consider = [&](const volume::QPoint& q) {
                const Q d2 = dist2_to_p(q);
                if (!found_q || d2 < q_d2) {
                    found_q = true;
                    q_best = q;
                    q_d2 = d2;
                }
            };

            // 1. 8 corners of the half-ULP box B.
            for (int mask = 0; mask < 8; ++mask) {
                const volume::QPoint c = {
                    {(mask & 1) ? bhi[0] : blo[0],
                     (mask & 2) ? bhi[1] : blo[1],
                     (mask & 4) ? bhi[2] : blo[2]}};
                if (in_tet(c)) consider(c);
            }
            // 2. 4 vertices of the tet T.
            for (int k = 0; k < 4; ++k) {
                if (in_box(vq[k])) consider(vq[k]);
            }
            // 3. 12 edges of B intersected with the 4 face planes of T.
            for (int d = 0; d < 3; ++d) {
                const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
                for (int m = 0; m < 4; ++m) {
                    volume::QPoint q;
                    q[d1] = (m & 1) ? bhi[d1] : blo[d1];
                    q[d2] = (m & 2) ? bhi[d2] : blo[d2];
                    for (int k = 0; k < 4; ++k) {
                        if (ak[k][d].get_sign() == 0) continue;
                        const Q rhs = Q(0.) - (ck[k] + ak[k][d1] * q[d1] + ak[k][d2] * q[d2]);
                        const Q coord = rhs / ak[k][d];
                        if (coord < blo[d] || coord > bhi[d]) continue;
                        q[d] = coord;
                        if (in_tet(q)) consider(q);
                    }
                }
            }
            // 4. 6 edges of T intersected with the 6 face planes of B.
            for (const auto& e : kEdges) {
                const auto& u = vq[e[0]];
                const auto& v = vq[e[1]];
                const volume::QPoint dir = sub_q(v, u);
                for (int d = 0; d < 3; ++d) {
                    if (dir[d].get_sign() == 0) continue;
                    for (int side = 0; side < 2; ++side) {
                        const Q& bound = side == 0 ? blo[d] : bhi[d];
                        const Q s = (bound - u[d]) / dir[d];
                        if (s.get_sign() < 0 || s > Q(1.)) continue;
                        volume::QPoint q;
                        for (int c = 0; c < 3; ++c) {
                            q[c] = c == d ? bound : (u[c] + s * dir[c]);
                        }
                        if (in_box(q)) consider(q);
                    }
                }
            }

            if (!found_q) continue;
            if (best_t < 0 || q_d2 < best_d2) {
                Eigen::Vector4d b;
                std::array<Q, 4> lq;
                for (int k = 0; k < 4; ++k) {
                    lq[k] = (dot_q(ak[k], q_best) + ck[k]) / abs_vol;
                    b[k] = lq[k].to_double();
                }
                b = b.cwiseMax(0.);
                b /= b.sum();
                best_t = int64_t(t);
                best_b = b;
                best_exact = lq;
                best_d2 = q_d2;
            }
        }
        if (best_t >= 0) {
            if (exact_bary) *exact_bary = best_exact;
            return {best_t, best_b};
        }
    }
    return {-1, Eigen::Vector4d::Zero()};
}

} // namespace wmtk::components::tracking
