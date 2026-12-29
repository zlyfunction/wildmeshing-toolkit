#include "tracking.hpp"

#include "volume_geometry.hpp"

#include <wmtk/utils/Logger.hpp>

#include <algorithm>

namespace wmtk::components::tracking {

Tracking::Tracking(const history::SurfaceHistory& h, const SurfaceMapOptions& options)
    : m_map(h, options)
{
    m_output.ids = h.output_vertex_ids;
    m_input.ids = h.input_vertex_ids;
    for (Naming* n : {&m_output, &m_input}) {
        for (uint64_t v = 0; v < n->ids.size(); ++v) {
            if (n->ids[v] != history::kNoVertex) n->history_vertex[n->ids[v]] = v;
        }
    }
    if (output_by_vertices()) {
        m_output_face_of = faces_by_corners(m_map.output_faces(), m_map.output_face_alive());
    }
    if (input_by_vertices()) {
        m_input_face_of = faces_by_corners(m_map.input_faces(), m_map.input_face_alive());
    }
}

Tracking Tracking::load(const std::string& path, const SurfaceMapOptions& options)
{
    return Tracking(history::SurfaceHistory::load(path), options);
}

std::map<std::array<uint64_t, 3>, uint64_t> Tracking::faces_by_corners(
    const std::vector<std::array<uint64_t, 3>>& faces,
    const std::vector<uint8_t>& alive)
{
    std::map<std::array<uint64_t, 3>, uint64_t> out;
    for (uint64_t f = 0; f < faces.size(); ++f) {
        if (!alive[f]) continue;
        std::array<uint64_t, 3> key = faces[f];
        std::sort(key.begin(), key.end());
        out[key] = f;
    }
    return out;
}

std::vector<std::array<uint64_t, 3>> Tracking::triangles(
    const Naming& naming,
    const std::vector<std::array<uint64_t, 3>>& faces,
    const std::vector<uint8_t>& alive)
{
    std::vector<std::array<uint64_t, 3>> out;
    for (uint64_t f = 0; f < faces.size(); ++f) {
        if (!alive[f]) continue;
        std::array<uint64_t, 3> t = faces[f];
        if (!naming.ids.empty()) {
            for (uint64_t& v : t) v = v < naming.ids.size() ? naming.ids[v] : kNoId;
        }
        out.push_back(t);
    }
    return out;
}

SurfacePoint Tracking::by_vertices(
    const Naming& naming,
    const std::vector<std::array<uint64_t, 3>>& faces,
    const std::map<std::array<uint64_t, 3>, uint64_t>& face_of,
    const std::array<uint64_t, 3>& vertices,
    const Eigen::Vector3d& bary,
    const Eigen::Vector3d& lo)
{
    // The face of the history with those corners, the coordinates put in its corner order.
    std::array<uint64_t, 3> h;
    for (int k = 0; k < 3; ++k) {
        const auto it = naming.history_vertex.find(vertices[k]);
        if (it == naming.history_vertex.end()) return {kNoId, Eigen::Vector3d::Zero()};
        h[k] = it->second;
    }
    std::array<uint64_t, 3> key = h;
    std::sort(key.begin(), key.end());
    const auto it = face_of.find(key);
    if (it == face_of.end()) return {kNoId, Eigen::Vector3d::Zero()};
    Eigen::Vector3d b = Eigen::Vector3d::Zero(), b_lo = Eigen::Vector3d::Zero();
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k < 3; ++k) {
            if (faces[it->second][c] == h[k]) {
                b[c] = bary[k];
                b_lo[c] = lo[k];
            }
        }
    }
    return {it->second, b, b_lo};
}

std::vector<std::array<uint64_t, 3>> Tracking::output_triangles() const
{
    return triangles(m_output, m_map.output_faces(), m_map.output_face_alive());
}

std::vector<std::array<uint64_t, 3>> Tracking::input_triangles() const
{
    return triangles(m_input, m_map.input_faces(), m_map.input_face_alive());
}

std::vector<OutputPoint> Tracking::to_output(
    const std::vector<InputPoint>& points,
    MapWarnings* warnings) const
{
    std::vector<SurfacePoint> pts;
    pts.reserve(points.size());
    for (const InputPoint& p : points) {
        pts.push_back(
            input_by_vertices() ? by_vertices(
                                      m_input,
                                      m_map.input_faces(),
                                      m_input_face_of,
                                      p.vertices,
                                      p.bary,
                                      p.lo)
                                : SurfacePoint{p.face, p.bary, p.lo});
    }
    const std::vector<SurfacePoint> mapped = m_map.to_output(std::move(pts), warnings);
    const auto& faces = m_map.output_faces();
    const auto& alive = m_map.output_face_alive();
    std::vector<OutputPoint> out(mapped.size());
    for (size_t i = 0; i < mapped.size(); ++i) {
        const SurfacePoint& p = mapped[i];
        if (p.face >= faces.size() || !alive[p.face]) continue;
        out[i].bary = p.bary;
        out[i].lo = p.lo;
        if (!output_by_vertices()) {
            out[i].face = p.face;
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const uint64_t v = faces[p.face][k];
            out[i].vertices[k] = v < m_output.ids.size() ? m_output.ids[v] : kNoId;
        }
    }
    return out;
}

std::vector<InputPoint> Tracking::to_input(
    const std::vector<OutputPoint>& points,
    MapWarnings* warnings) const
{
    const auto& faces = m_map.output_faces();
    const auto& alive = m_map.output_face_alive();
    std::vector<SurfacePoint> pts(points.size(), SurfacePoint{kNoId, Eigen::Vector3d::Zero()});
    for (size_t i = 0; i < points.size(); ++i) {
        const OutputPoint& p = points[i];
        if (output_by_vertices()) {
            pts[i] = by_vertices(m_output, faces, m_output_face_of, p.vertices, p.bary, p.lo);
        } else if (p.face < faces.size() && alive[p.face]) {
            pts[i] = {p.face, p.bary, p.lo};
        }
    }
    const std::vector<SurfacePoint> mapped = m_map.to_input(std::move(pts), warnings);
    const auto& in_faces = m_map.input_faces();
    const auto& in_alive = m_map.input_face_alive();
    std::vector<InputPoint> out(mapped.size());
    for (size_t i = 0; i < mapped.size(); ++i) {
        const SurfacePoint& p = mapped[i];
        if (p.face >= in_faces.size() || !in_alive[p.face]) continue;
        out[i].bary = p.bary;
        out[i].lo = p.lo;
        if (!input_by_vertices()) {
            out[i].face = p.face;
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const uint64_t v = in_faces[p.face][k];
            out[i].vertices[k] = v < m_input.ids.size() ? m_input.ids[v] : kNoId;
        }
    }
    return out;
}

CurveTracking::CurveTracking(const history::CurveHistory& h, const CurveMapOptions& options)
    : m_map(h, options)
    , m_output_ids(h.output_vertex_ids)
{
    for (uint64_t v = 0; v < m_output_ids.size(); ++v) {
        if (m_output_ids[v] != history::kNoVertex) m_history_vertex[m_output_ids[v]] = v;
    }
}

CurveTracking CurveTracking::load(const std::string& path, const CurveMapOptions& options)
{
    return CurveTracking(history::CurveHistory::load(path), options);
}

std::vector<std::array<uint64_t, 2>> CurveTracking::output_segments() const
{
    std::vector<std::array<uint64_t, 2>> out;
    const auto& segments = m_map.output_segments();
    for (uint64_t f = 0; f < segments.size(); ++f) {
        if (!m_map.output_segment_alive()[f]) continue;
        std::array<uint64_t, 2> s = segments[f];
        if (output_by_vertices()) {
            for (uint64_t& v : s) v = v < m_output_ids.size() ? m_output_ids[v] : kNoId;
        }
        out.push_back(s);
    }
    return out;
}

std::vector<OutputCurvePoint> CurveTracking::to_output(
    const std::vector<InputCurvePoint>& points,
    CurveMapWarnings* warnings) const
{
    std::vector<CurvePoint> pts;
    pts.reserve(points.size());
    for (const InputCurvePoint& p : points) pts.push_back({p.segment, p.bary, p.lo});
    const std::vector<CurvePoint> mapped = m_map.to_output(std::move(pts), warnings);
    const auto& segments = m_map.output_segments();
    const auto& alive = m_map.output_segment_alive();
    std::vector<OutputCurvePoint> out(mapped.size());
    for (size_t i = 0; i < mapped.size(); ++i) {
        const CurvePoint& p = mapped[i];
        if (p.segment >= segments.size() || !alive[p.segment]) continue;
        out[i].bary = p.bary;
        out[i].lo = p.lo;
        if (!output_by_vertices()) {
            out[i].segment = p.segment;
            continue;
        }
        for (int k = 0; k < 2; ++k) {
            const uint64_t v = segments[p.segment][k];
            out[i].vertices[k] = v < m_output_ids.size() ? m_output_ids[v] : kNoId;
        }
    }
    return out;
}

std::vector<InputCurvePoint> CurveTracking::to_input(
    const std::vector<OutputCurvePoint>& points,
    CurveMapWarnings* warnings) const
{
    const auto& segments = m_map.output_segments();
    const auto& alive = m_map.output_segment_alive();
    // A point named by vertices: the segment of the last state with those ends, and the
    // coordinates in its order.
    std::map<std::array<uint64_t, 2>, uint64_t> segment_of;
    if (output_by_vertices()) {
        for (uint64_t f = 0; f < segments.size(); ++f) {
            if (!alive[f]) continue;
            const uint64_t a = std::min(segments[f][0], segments[f][1]);
            const uint64_t b = std::max(segments[f][0], segments[f][1]);
            segment_of[{{a, b}}] = f;
        }
    }
    std::vector<CurvePoint> pts(points.size(), CurvePoint{kNoId, Eigen::Vector2d::Zero()});
    for (size_t i = 0; i < points.size(); ++i) {
        const OutputCurvePoint& p = points[i];
        if (!output_by_vertices()) {
            if (p.segment < segments.size() && alive[p.segment]) {
                pts[i] = {p.segment, p.bary, p.lo};
            }
            continue;
        }
        const auto i0 = m_history_vertex.find(p.vertices[0]);
        const auto i1 = m_history_vertex.find(p.vertices[1]);
        if (i0 == m_history_vertex.end() || i1 == m_history_vertex.end()) continue;
        const uint64_t a = std::min(i0->second, i1->second), b = std::max(i0->second, i1->second);
        const auto it = segment_of.find({{a, b}});
        if (it == segment_of.end()) continue;
        const bool same_order = segments[it->second][0] == i0->second;
        pts[i] = {
            it->second,
            same_order ? p.bary : Eigen::Vector2d(p.bary[1], p.bary[0]),
            same_order ? p.lo : Eigen::Vector2d(p.lo[1], p.lo[0])};
    }
    const std::vector<CurvePoint> mapped = m_map.to_input(std::move(pts), warnings);
    std::vector<InputCurvePoint> out(mapped.size());
    for (size_t i = 0; i < mapped.size(); ++i) {
        if (mapped[i].segment < m_map.input_segments().size()) {
            out[i] = {mapped[i].segment, mapped[i].bary, mapped[i].lo};
        }
    }
    return out;
}

std::vector<FeaturePoint> CurveTracking::feature_points() const
{
    std::vector<FeaturePoint> out;
    for (const auto& [in, v] : m_map.feature_points()) {
        uint64_t o = v;
        if (output_by_vertices()) o = v < m_output_ids.size() ? m_output_ids[v] : kNoId;
        out.push_back({in, o == history::kNoVertex ? kNoId : o});
    }
    return out;
}

nlohmann::json warnings_report(const MapWarnings& w)
{
    return {
        {"total", w.total()},
        {"not_a_disk", w.not_a_disk},
        {"flat_triangle", w.flat_triangle},
        {"inverted", w.inverted},
        {"merged_faces", w.merged_faces},
        {"unlocated", w.unlocated},
        {"replaced", w.replaced}};
}

nlohmann::json warnings_report(const CurveMapWarnings& w)
{
    return {
        {"total", w.total()},
        {"topology", w.topology},
        {"merged_segments", w.merged_segments},
        {"overlapping", w.overlapping},
        {"unlocated", w.unlocated},
        {"replaced", w.replaced}};
}

nlohmann::json stats_report(const VolumeMapStats& s)
{
    return {
        {"built", s.built},
        {"failed", s.failed},
        {"failures", s.failures},
        {"real_pairs", s.real_pairs},
        {"fallback_pairs", s.fallback_pairs},
        {"real_rejected_winding", s.real_rejected_winding},
        {"exact_pairs", s.exact_pairs},
        {"two_centres", s.two_centres},
        {"tailed", s.tailed},
        {"most_terms", s.most_terms},
        {"uncertified", s.uncertified},
        {"tet_uncertified", s.tet_uncertified},
        {"tet_wrong_region", s.tet_wrong_region},
        {"decompositions", s.decompositions},
        {"surface_not_kept", s.surface_not_kept},
        {"inverted_ops", s.inverted_ops},
        {"region_changed", s.region_changed},
        {"through_failed", s.through_failed},
        {"kept", s.kept},
        {"kept_bytes", s.kept_bytes}};
}

VolumeTracking::VolumeTracking(
    const history::SurfaceHistory& surface,
    history::VolumeHistory volume,
    const MeshData& input_mesh,
    const MeshData& output_mesh,
    const VolumeMapOptions& options)
    : VolumeTracking(surface, std::move(volume), options)
{
    // Exact positions are not read: the map works on V. Warned, not refused as by the components
    // outside simwild, topological_offset and manifold_extraction (io::takes_exact_positions()):
    // input_mesh is typically simwild's history_input, the embedding before optimization, whose
    // vertices where the input surfaces cross are exact.
    for (const auto& [mesh, what] :
         {std::pair{&input_mesh, "input_mesh"}, std::pair{&output_mesh, "output_mesh"}}) {
        if (mesh->V_exact.empty()) continue;
        logger().warn(
            "VolumeTracking's {}: its exact vertex positions (V_rational, {} vertices) are not "
            "read; the map works on V, their rounding",
            what,
            mesh->V_exact.rows.size());
    }
    m_in.emplace(std::make_shared<const TetMeshData>(tet_mesh_data(input_mesh)));
    m_out.emplace(std::make_shared<const TetMeshData>(tet_mesh_data(output_mesh)));
}

VolumeTracking::VolumeTracking(
    const history::SurfaceHistory& surface,
    history::VolumeHistory volume,
    const VolumeMapOptions& options)
    : m_map(std::make_shared<const VolumeMap>(surface, std::move(volume), options))
{}

VolumeTracking VolumeTracking::load(
    const std::string& surface_history,
    const std::string& volume_history,
    const std::string& input_mesh,
    const std::string& output_mesh,
    const VolumeMapOptions& options)
{
    return VolumeTracking(
        history::SurfaceHistory::load(surface_history),
        history::VolumeHistory::load(volume_history),
        read_tet_mesh(input_mesh),
        read_tet_mesh(output_mesh),
        options);
}

const TetMeshData& VolumeTracking::input_mesh() const
{
    if (!m_in) log_and_throw_error("VolumeTracking: made without meshes, it has no input mesh");
    return m_in->mesh();
}

const TetMeshData& VolumeTracking::output_mesh() const
{
    if (!m_out) log_and_throw_error("VolumeTracking: made without meshes, it has no output mesh");
    return m_out->mesh();
}

std::vector<VolumePoint> VolumeTracking::map_positions(
    const std::vector<Eigen::Vector3d>& positions,
    const bool forward,
    const std::vector<uint32_t>& regions,
    const std::vector<Eigen::Vector3d>& positions_lo) const
{
    if (!regions.empty() && regions.size() != positions.size()) {
        log_and_throw_error(
            "VolumeTracking::map_positions: {} regions for {} positions",
            regions.size(),
            positions.size());
    }
    if (!positions_lo.empty() && positions_lo.size() != positions.size()) {
        log_and_throw_error(
            "VolumeTracking::map_positions: {} low parts for {} positions",
            positions_lo.size(),
            positions.size());
    }
    std::vector<VolumePoint> pts(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        pts[i].position = positions[i];
        if (!regions.empty()) pts[i].region = regions[i];
        if (!positions_lo.empty()) pts[i].lo = positions_lo[i];
    }
    return forward ? m_map->to_output(std::move(pts)) : m_map->to_input(std::move(pts));
}

std::vector<TetPoint> VolumeTracking::to_output(const std::vector<TetPoint>& points) const
{
    return map_points(points, true);
}

std::vector<TetPoint> VolumeTracking::to_input(const std::vector<TetPoint>& points) const
{
    return map_points(points, false);
}

std::vector<TetPoint> VolumeTracking::map_points(
    const std::vector<TetPoint>& points,
    const bool forward) const
{
    if (!has_meshes()) {
        log_and_throw_error(
            "VolumeTracking: tet points need the meshes; map_positions() maps "
            "positions without them");
    }
    const TetMeshData& from = forward ? input_mesh() : output_mesh();
    const TetMeshData& to = forward ? output_mesh() : input_mesh();
    const TetLocator& locate = forward ? *m_out : *m_in;
    // A point of no tet, or with coordinates that are not numbers, is left without a position,
    // which the map passes by, and comes back with no tet.
    const auto valid = [&](const TetPoint& p) {
        return p.tet < from.tets.size() && p.bary.allFinite() && p.lo.allFinite();
    };
    using Q = wmtk::Rational;
    const auto in_tet_q =
        [](const TetMeshData& mesh, const uint64_t tet_idx, const volume::QPoint& x) -> bool {
        const auto& tv = mesh.tets[tet_idx];
        const auto l = volume::q_barycentric(
            x,
            volume::to_q(mesh.vertices[tv[0]]),
            volume::to_q(mesh.vertices[tv[1]]),
            volume::to_q(mesh.vertices[tv[2]]),
            volume::to_q(mesh.vertices[tv[3]]));
        if (!l) return false;
        for (const Q& c : *l) {
            if (c.get_sign() < 0) return false;
        }
        return true;
    };
    const auto tp_to_vp = [&](const TetMeshData& mesh, const TetPoint& tp) -> VolumePoint {
        VolumePoint vp;
        if (!(tp.tet < mesh.tets.size() && tp.bary.allFinite() && tp.lo.allFinite())) return vp;
        const auto& t = mesh.tets[tp.tet];
        const bool positive_tet = volume::orient(
                                      mesh.vertices[t[0]],
                                      mesh.vertices[t[1]],
                                      mesh.vertices[t[2]],
                                      mesh.vertices[t[3]]) > 0;
        // a low part alone is the point's one further term
        const std::vector<Eigen::Vector4d> tail =
            tp.tail.empty() && !tp.lo.isZero(0) ? std::vector<Eigen::Vector4d>{tp.lo} : tp.tail;
        if (tail.empty()) {
            Eigen::Vector3d x = Eigen::Vector3d::Zero();
            for (int k = 0; k < 4; ++k) x += tp.bary[k] * mesh.vertices[t[k]];
            vp.position = x;
            if (positive_tet && x.allFinite() &&
                !volume::inside(
                    x,
                    mesh.vertices[t[0]],
                    mesh.vertices[t[1]],
                    mesh.vertices[t[2]],
                    mesh.vertices[t[3]])) {
                Q sum(0.);
                bool nonneg = true;
                for (int k = 0; k < 4; ++k) {
                    const Q bk(tp.bary[k]);
                    if (bk.get_sign() < 0) nonneg = false;
                    sum = sum + bk;
                }
                if (nonneg && sum.get_sign() > 0) {
                    volume::QPoint xq = {{Q(0.), Q(0.), Q(0.)}};
                    for (int k = 0; k < 4; ++k) {
                        const Q bk(tp.bary[k]);
                        for (int d = 0; d < 3; ++d) xq[d] = xq[d] + bk * Q(mesh.vertices[t[k]][d]);
                    }
                    for (int d = 0; d < 3; ++d) xq[d] = xq[d] / sum;
                    vp.exact = std::make_shared<volume::QPoint>(std::move(xq));
                }
            }
        } else {
            // with further terms: the point exactly, stored with as many (VolumePoint::tail)
            volume::QPoint xq = {{Q(0.), Q(0.), Q(0.)}};
            Q sum(0.);
            bool nonneg = true;
            for (int k = 0; k < 4; ++k) {
                Q bk(tp.bary[k]);
                for (const auto& tl : tail) bk = bk + Q(tl[k]);
                if (bk.get_sign() < 0) nonneg = false;
                sum = sum + bk;
                for (int d = 0; d < 3; ++d) xq[d] = xq[d] + bk * Q(mesh.vertices[t[k]][d]);
            }
            if (sum.get_sign() == 0) return vp;
            for (int d = 0; d < 3; ++d) xq[d] = xq[d] / sum;
            volume::QPoint rem = xq;
            vp.position = volume::to_d(rem);
            for (int d = 0; d < 3; ++d) rem[d] = rem[d] - Q(vp.position[d]);
            volume::QPoint carried = volume::to_q(vp.position);
            for (size_t l = 0; l < tail.size(); ++l) {
                const Eigen::Vector3d term = volume::to_d(rem);
                vp.tail.push_back(term);
                for (int d = 0; d < 3; ++d) {
                    rem[d] = rem[d] - Q(term[d]);
                    carried[d] = carried[d] + Q(term[d]);
                }
            }
            if (positive_tet && nonneg && sum.get_sign() > 0 && !in_tet_q(mesh, tp.tet, carried)) {
                vp.exact = std::make_shared<volume::QPoint>(std::move(xq));
            }
        }
        // its region, by the labels of the groups the file lists its tet in; else the region
        // of the tet the map finds it in
        const auto r = m_map->region_of_groups(mesh.group_sets[mesh.groups[tp.tet]]);
        if (r) vp.region = *r;
        return vp;
    };
    const auto store_tet_bary =
        [](TetPoint& dst, const size_t tet, const std::array<Q, 4>& l, const size_t n_tail) {
            dst.tet = tet;
            dst.tail.clear();
            dst.lo = Eigen::Vector4d::Zero();
            std::array<Q, 4> r = l;
            for (int k = 0; k < 4; ++k) {
                dst.bary[k] = r[k].to_double();
                r[k] = r[k] - Q(dst.bary[k]);
            }
            for (size_t n = 0; n < n_tail; ++n) {
                Eigen::Vector4d term;
                for (int k = 0; k < 4; ++k) {
                    term[k] = r[k].to_double();
                    r[k] = r[k] - Q(term[k]);
                }
                dst.tail.push_back(term);
            }
            if (!dst.tail.empty()) dst.lo = dst.tail[0];
        };
    std::vector<VolumePoint> pts(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        if (!valid(points[i])) continue;
        pts[i] = tp_to_vp(from, points[i]);
    }
    std::vector<VolumePoint> there = forward ? m_map->to_output(pts) : m_map->to_input(pts);
    // The region of each set of groups the other mesh lists tets in.
    std::vector<uint32_t> region_of_set;
    for (const auto& g : to.group_sets) {
        region_of_set.push_back(m_map->region_of_groups(g).value_or(VolumePoint::kAnyRegion));
    }
    const auto exact_and_pad = [](const VolumePoint& vp) {
        volume::QPoint x = vp.exact ? *vp.exact : volume::to_q(vp.position);
        Eigen::Vector3d pad = Eigen::Vector3d::Zero();
        if (!vp.exact) {
            for (const auto& tl : vp.tail) {
                for (int d = 0; d < 3; ++d) {
                    x[d] = x[d] + Q(tl[d]);
                    pad[d] += std::abs(tl[d]);
                }
            }
        }
        return std::make_pair(std::move(x), pad);
    };
    constexpr size_t kMostTetTerms = 8;
    std::vector<TetPoint> out(points.size());
    std::vector<std::optional<uint32_t>> pref_groups(points.size());
    std::vector<std::optional<std::array<Q, 4>>> exact_bary(points.size());
    std::vector<size_t> need_region;
    for (size_t i = 0; i < points.size(); ++i) {
        if (!valid(points[i])) continue;
        // a tet of the region the point ended in, else of a set of groups with its tet's names,
        // else any holding it
        std::optional<uint32_t> g;
        if (there[i].region != VolumePoint::kAnyRegion) {
            const auto it = std::find(region_of_set.begin(), region_of_set.end(), there[i].region);
            if (it != region_of_set.end()) g = uint32_t(it - region_of_set.begin());
        }
        if (!g) {
            const auto& names = from.group_sets[from.groups[points[i].tet]];
            const auto it = std::find(to.group_sets.begin(), to.group_sets.end(), names);
            if (it != to.group_sets.end()) g = uint32_t(it - to.group_sets.begin());
        }
        pref_groups[i] = g;
        const auto [t, b] =
            g ? locate.locate(there[i].position, *g) : locate.locate(there[i].position);
        if (t < 0) {
            const uint32_t pref_group = g.value_or(uint32_t(-1));
            const bool own_only = g.has_value();
            if (there[i].exact || !there[i].tail.empty()) {
                const auto [x, pad] = exact_and_pad(there[i]);
                const auto [te, l] =
                    locate.locate_exact(there[i].position, x, pad, pref_group, own_only);
                if (te >= 0) {
                    exact_bary[i] = l;
                    store_tet_bary(out[i], size_t(te), l, there[i].tail.size());
                    continue;
                }
            } else {
                std::array<Q, 4> lu;
                const auto [tu, bu] =
                    locate.locate_within_ulp(there[i].position, pref_group, &lu, own_only);
                if (tu >= 0) {
                    out[i] = {uint64_t(tu), bu, Eigen::Vector4d::Zero(), {}};
                    exact_bary[i] = lu;
                    continue;
                }
            }
            if (g && there[i].position.allFinite()) need_region.push_back(i);
            continue;
        }
        if (g && to.groups[size_t(t)] != *g) {
            // locate() fell back to another region (own = false) because double rounding crossed
            // an interface on a thin tet. Never silently return another region; defer to adaptive
            // precision escalation below.
            if (there[i].position.allFinite()) need_region.push_back(i);
            continue;
        }
        out[i] = {uint64_t(t), b, Eigen::Vector4d::Zero(), {}};
        if (there[i].tail.empty() && !there[i].exact) continue;
        // A point with further terms or an exact position: its coordinates exactly, in the tet of
        // the located one's group that holds it exactly (the located one, but for a rounding in a
        // thin tet), as many terms as it has.
        const auto [x, pad_unused] = exact_and_pad(there[i]);
        (void)pad_unused;
        const auto coords = [&](const size_t tet) -> std::optional<std::array<Q, 4>> {
            const auto& tv = to.tets[tet];
            const auto l = volume::q_barycentric(
                x,
                volume::to_q(to.vertices[tv[0]]),
                volume::to_q(to.vertices[tv[1]]),
                volume::to_q(to.vertices[tv[2]]),
                volume::to_q(to.vertices[tv[3]]));
            if (!l) return std::nullopt;
            for (const Q& c : *l) {
                if (c.get_sign() < 0) return std::nullopt;
            }
            return l;
        };
        std::optional<std::array<Q, 4>> l = coords(size_t(t));
        size_t tet = size_t(t);
        if (!l) {
            const uint32_t group = to.groups[size_t(t)];
            const Eigen::Vector3d p = there[i].position;
            for (size_t k = 0; k < to.tets.size() && !l; ++k) {
                if (to.groups[k] != group) continue;
                Eigen::Vector3d lo = to.vertices[to.tets[k][0]], hi = lo;
                for (int c = 1; c < 4; ++c) {
                    lo = lo.cwiseMin(to.vertices[to.tets[k][c]]);
                    hi = hi.cwiseMax(to.vertices[to.tets[k][c]]);
                }
                const double m = 1e-12 * ((hi - lo).maxCoeff() + hi.cwiseAbs().maxCoeff());
                if (((p.array() < lo.array() - m) || (p.array() > hi.array() + m)).any()) continue;
                if ((l = coords(k))) tet = k;
            }
        }
        if (!l && there[i].exact) {
            const auto [te, le] = locate.locate_exact(
                there[i].position,
                x,
                Eigen::Vector3d::Zero(),
                g.value_or(to.groups[size_t(t)]),
                g.has_value());
            if (te >= 0) {
                tet = size_t(te);
                l = le;
            }
        }
        if (!l) continue; // out of the mesh's tets exactly: the located coordinates stand
        exact_bary[i] = *l;
        store_tet_bary(out[i], tet, *l, there[i].tail.size());
    }

    // Adaptive precision escalation for points whose rounded image missed their known region
    // (e.g. a double position rounded across an interface of a very thin tet). First check exact
    // containment of the existing image in *g, then request a certified higher-precision image
    // from VolumeMap (with exact rational output retained so points lying exactly on a slanted
    // interface stay inside their region) until a tet of *g holds it exactly. Never silently
    // return a tet of another region.
    if (!need_region.empty()) {
        std::vector<size_t> remaining;
        remaining.reserve(need_region.size());
        for (const size_t i : need_region) {
            const uint32_t g = *pref_groups[i];
            const auto [x, pad] = exact_and_pad(there[i]);
            const auto [te, le] = locate.locate_exact(there[i].position, x, pad, g, true);
            if (te >= 0) {
                exact_bary[i] = le;
                store_tet_bary(out[i], size_t(te), le, there[i].tail.size());
            } else {
                remaining.push_back(i);
            }
        }
        if (!remaining.empty()) {
            std::vector<VolumePoint> src_sub;
            src_sub.reserve(remaining.size());
            for (const size_t i : remaining) src_sub.push_back(pts[i]);
            std::vector<VolumePoint> imgs =
                m_map->map_at_level(std::move(src_sub), forward, 1, true);
            std::vector<size_t> unresolved;
            for (size_t m = 0; m < remaining.size(); ++m) {
                const size_t i = remaining[m];
                const uint32_t g = *pref_groups[i];
                int64_t te = -1;
                std::array<Q, 4> le = {{Q(0.), Q(0.), Q(0.), Q(0.)}};
                if (imgs[m].position.allFinite()) {
                    const auto [x, pad] = exact_and_pad(imgs[m]);
                    std::tie(te, le) = locate.locate_exact(imgs[m].position, x, pad, g, true);
                }
                if (te >= 0) {
                    there[i] = std::move(imgs[m]);
                    exact_bary[i] = le;
                    store_tet_bary(out[i], size_t(te), le, there[i].tail.size());
                } else {
                    unresolved.push_back(i);
                }
            }
            if (!unresolved.empty()) {
                for (const size_t i : unresolved) out[i] = TetPoint{};
                m_map->record_tet_wrong_region(unresolved.size());
                logger().warn(
                    "volume tracking: {} output TetPoint(s) could not be located in their expected "
                    "region even after adaptive precision escalation",
                    unresolved.size());
            }
        }
    }

    // Certify that each output TetPoint, when read back via tp_to_vp() on the input side of a
    // subsequent map_points() call, still maps back to pts[i] within VolumeMap's source_accuracy.
    // Storing a double VolumePoint as 4 double barycentric weights can shift its reconstructed
    // double position by a few 1e-17 * diag; near an ultra-thin tet that shift can break the
    // return map silently. Whenever the read-back VolumePoint fails VolumeMap::certify_images(),
    // add exact barycentric tail terms (across all three locate branches) until it passes.
    if (m_map->certify_enabled()) {
        const auto same_vp = [](const VolumePoint& a, const VolumePoint& b) {
            if (a.position != b.position || a.region != b.region || a.tail != b.tail) return false;
            if (bool(a.exact) != bool(b.exact)) return false;
            if (a.exact) {
                for (int d = 0; d < 3; ++d) {
                    if ((*a.exact)[d] != (*b.exact)[d]) return false;
                }
            }
            return true;
        };
        const auto ensure_exact_bary = [&](const size_t i) -> bool {
            if (exact_bary[i]) return true;
            volume::QPoint x = there[i].exact ? *there[i].exact : volume::to_q(there[i].position);
            Eigen::Vector3d pad = Eigen::Vector3d::Zero();
            if (!there[i].exact) {
                for (const auto& tl : there[i].tail) {
                    for (int d = 0; d < 3; ++d) {
                        x[d] = x[d] + Q(tl[d]);
                        pad[d] += std::abs(tl[d]);
                    }
                }
            }
            const auto coords_nonneg = [&](const size_t tet) -> std::optional<std::array<Q, 4>> {
                const auto& tv = to.tets[tet];
                const auto l = volume::q_barycentric(
                    x,
                    volume::to_q(to.vertices[tv[0]]),
                    volume::to_q(to.vertices[tv[1]]),
                    volume::to_q(to.vertices[tv[2]]),
                    volume::to_q(to.vertices[tv[3]]));
                if (!l) return std::nullopt;
                for (const Q& c : *l) {
                    if (c.get_sign() < 0) return std::nullopt;
                }
                return l;
            };
            if (auto l = coords_nonneg(size_t(out[i].tet))) {
                exact_bary[i] = *l;
                return true;
            }
            const uint32_t pref = pref_groups[i].value_or(to.groups[size_t(out[i].tet)]);
            const bool own_only = pref_groups[i].has_value();
            const auto [te, le] = locate.locate_exact(there[i].position, x, pad, pref, own_only);
            if (te >= 0) {
                out[i].tet = uint64_t(te);
                exact_bary[i] = le;
                return true;
            }
            if (!there[i].exact && there[i].tail.empty()) {
                std::array<Q, 4> lu;
                const auto [tu, bu] =
                    locate.locate_within_ulp(there[i].position, pref, &lu, own_only);
                (void)bu;
                if (tu >= 0) {
                    out[i].tet = uint64_t(tu);
                    exact_bary[i] = lu;
                    return true;
                }
            }
            // If locate() hit a neighbouring tet of the same region via its 1e-9 * size slack
            // while the true exact image lies on a slanted interface of another tet in `pref`
            // (so rounded coordinates crossed slightly into a neighbouring region), ask VolumeMap
            // for the exact rational image before falling back to clamping onto the slack tet.
            if (pref_groups[i] && !there[i].exact) {
                std::vector<VolumePoint> imgs = m_map->map_at_level({pts[i]}, forward, 1, true);
                if (!imgs.empty() && imgs[0].position.allFinite()) {
                    const auto [xh, padh] = exact_and_pad(imgs[0]);
                    const auto [th, lh] =
                        locate.locate_exact(imgs[0].position, xh, padh, *pref_groups[i], true);
                    if (th >= 0) {
                        there[i] = std::move(imgs[0]);
                        out[i].tet = uint64_t(th);
                        exact_bary[i] = lh;
                        return true;
                    }
                }
            }
            // Still slightly outside all tets (e.g. locate() hit via its 1e-9*size slack):
            // clamp exact barycentric weights in the located tet to the simplex and renormalize.
            const auto& tv = to.tets[size_t(out[i].tet)];
            if (auto l = volume::q_barycentric(
                    x,
                    volume::to_q(to.vertices[tv[0]]),
                    volume::to_q(to.vertices[tv[1]]),
                    volume::to_q(to.vertices[tv[2]]),
                    volume::to_q(to.vertices[tv[3]]))) {
                Q sum(0.);
                for (Q& c : *l) {
                    if (c.get_sign() < 0) c = Q(0.);
                    sum = sum + c;
                }
                if (sum.get_sign() > 0) {
                    for (Q& c : *l) c = c / sum;
                    exact_bary[i] = *l;
                    return true;
                }
            }
            return false;
        };

        std::vector<size_t> pending;
        std::vector<VolumePoint> src_batch, rb_batch;
        for (size_t i = 0; i < points.size(); ++i) {
            if (!valid(points[i]) || out[i].tet == kNoId || !there[i].position.allFinite()) {
                continue;
            }
            VolumePoint rb = tp_to_vp(to, out[i]);
            if (same_vp(rb, there[i])) continue;
            pending.push_back(i);
            src_batch.push_back(pts[i]);
            rb_batch.push_back(std::move(rb));
        }
        const int override_terms = detail::max_tet_tail_terms_override();
        const size_t cap_terms = override_terms >= 0 ? size_t(override_terms) : kMostTetTerms;
        size_t tet_uncertified_count = 0;
        while (!pending.empty()) {
            const std::vector<char> ok = m_map->certify_images(src_batch, rb_batch, forward);
            std::vector<size_t> next_pending;
            std::vector<VolumePoint> next_src, next_rb;
            for (size_t m = 0; m < pending.size(); ++m) {
                if (ok[m]) continue;
                const size_t i = pending[m];
                const size_t max_terms = override_terms >= 0
                                             ? cap_terms
                                             : std::max<size_t>(cap_terms, there[i].tail.size());
                if (out[i].tail.size() >= max_terms || !ensure_exact_bary(i)) {
                    ++tet_uncertified_count;
                    continue;
                }
                store_tet_bary(out[i], size_t(out[i].tet), *exact_bary[i], out[i].tail.size() + 1);
                next_pending.push_back(i);
                next_src.push_back(pts[i]);
                next_rb.push_back(tp_to_vp(to, out[i]));
            }
            pending = std::move(next_pending);
            src_batch = std::move(next_src);
            rb_batch = std::move(next_rb);
        }
        if (tet_uncertified_count > 0) {
            m_map->record_tet_uncertified(tet_uncertified_count);
            logger().warn(
                "volume tracking: {} output TetPoint(s) could not be certified after barycentric "
                "tail escalation",
                tet_uncertified_count);
        }
    }
    return out;
}

namespace detail {
int& max_tet_tail_terms_override()
{
    static int value = -1;
    return value;
}
} // namespace detail

} // namespace wmtk::components::tracking
