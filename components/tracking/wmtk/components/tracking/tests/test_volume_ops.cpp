// Volume maps of single operations. A small tet mesh goes through them by hand, recorded as
// TetMesh records its own (TetMesh.cpp): at each one the tracked faces around it, before and
// after, to a TrackedSurfaceRecorder, and the tets at its vertices to a VolumeRecorder. The
// map of the two histories must then take every point into its own region, orientation kept
// (det J > 0), and back.

#include <wmtk/components/tracking/VolumeMap.hpp>
#include <wmtk/components/tracking/volume_complex.hpp>
#include <wmtk/components/tracking/volume_geometry.hpp>
#include <wmtk/history/TrackedRecorder.hpp>
#include <wmtk/history/VolumeHistory.hpp>
#include <wmtk/utils/Rational.hpp>

#include <catch2/catch_test_macros.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

// Cases too slow for the Debug CI jobs, Windows Debug above all: Release builds only.
#ifdef NDEBUG
const std::string release_only = "";
#else
const std::string release_only = "[.]";
#endif

#include "volume_scene.hpp"


TEST_CASE("volume-ops", "[volume_map]" + release_only)
{
    // Runs of random operations on a grid of 4^3 cubes split by the plane z = 2, the tracked
    // surface between two regions, all of whose operations map and keep the surface. Together
    // they take every kind of local map (VolumeMap::op_kinds): direct collapses ("small", a side
    // alone, "single", both ends' stars), vertex moves ("move"), 4-4 swaps on the surface ("swap
    // side"), a surface vertex collapsed into one off the surface, mapped the other way round
    // ("interior j->i", "move i"), a side whose tets all hold the survivor ("vanishing side"),
    // and a side with a chord, through the decomposition ("split", "refined-a", "unsplit"),
    // which with one region all round, as in tetwild, takes the whole collapse through it. The
    // rarer kinds come in one run in a hundred: the seeds are those runs. A scene decides on
    // exact shapes (Scene::Shape), so a seed's run is the same on every platform; the kinds are
    // checked over the runs together all the same, which a rounding in the map's own choices
    // could only move from one run to another.
    struct Run
    {
        uint32_t seed;
        bool one_region;
    };
    const std::vector<Run> runs = {{3, false}, {24, false}, {105, false}, {105, true}};
    // the kinds the runs take, of two regions and of one
    std::array<std::multiset<std::string>, 2> got;
    for (const Run& run : runs) {
        const bool one_region = run.one_region;
        CAPTURE(one_region, run.seed);
        Scene sc = Scene::grid(4, 2, run.seed);
        sc.one_region = one_region;
        sc.start();
        const auto done = random_run(sc, run.seed, 3000);
        CHECK(done[0] > 0);
        CHECK(done[1] > 0);
        CHECK(done[2] > 0);
        const VolumeMap map(sc.surface_history(), sc.volume_history());
        map.build_all();
        CHECK(map.stats().failed == 0);
        CHECK(map.stats().surface_not_kept == 0);
        const std::multiset<std::string> k = kinds(map);
        got[one_region].insert(k.begin(), k.end());
        check_all_points(sc, map, 500);
        CHECK(map.stats().region_changed == 0);
    }
    const std::array<std::vector<std::string>, 2> want = {
        {{"move",
          "single",
          "small",
          "swap side",
          "interior j->i",
          "move i",
          "vanishing side",
          "split",
          "refined-a",
          "unsplit"},
         {"split", "refined-a", "unsplit"}}};
    for (const bool one_region : {false, true}) {
        for (const std::string& k : want[one_region]) {
            CAPTURE(one_region, k);
            CHECK(got[one_region].count(k) > 0);
        }
    }
}

TEST_CASE("volume-ops-exact-positions", "[volume_map]" + release_only)
{
    // The same runs with every odd vertex at an exact position 2^-70 off its double, as an
    // application's vertices not rounded yet are. A point then goes through tets of corners all
    // at their doubles, where it is placed as an exact sum of doubles, and tets with a corner off
    // its double, where it is placed exactly: each placing must stand for the point from then on
    // (an earlier sum of doubles left standing for it kept it where it was before; seen on a
    // three-sphere simwild history, points left in another region).
    using R = wmtk::Rational;
    const R off(0x1p-70);
    const auto exact = [&](const Eigen::Vector3d& p) {
        return history::ExactPoint{{R(p[0]) + off, R(p[1]) + off, R(p[2]) + off}};
    };
    for (const uint32_t seed : {3u, 24u}) {
        CAPTURE(seed);
        Scene sc = Scene::grid(4, 2, seed);
        sc.start();
        random_run(sc, seed, 1000);
        history::VolumeHistory vh = sc.volume_history();
        size_t off_double = 0;
        for (auto& e : vh.edits) {
            for (size_t v = 0; v < e.positions.size(); ++v) {
                if (e.vertices[v] % 2 == 0) continue;
                e.exact[uint32_t(v)] = exact(e.positions[v]);
                ++off_double;
            }
            for (const auto& [v, p] : e.moved) {
                if (e.vertices[v] % 2) e.moved_exact[v] = exact(p);
            }
        }
        REQUIRE(off_double > 0);
        // as doubles (where every placing is the one that stands for the point), and certified
        for (const bool certify : {false, true}) {
            CAPTURE(certify);
            VolumeMapOptions o;
            o.certify = certify;
            const VolumeMap map(sc.surface_history(), vh, o);
            check_all_points(sc, map, 500);
            CHECK(map.stats().region_changed == 0);
        }
    }
}

TEST_CASE("volume-ops-exact-shapes", "[volume_map]")
{
    // A scene's operations compare tet shapes exactly: where doubles cannot tell two apart --
    // congruent tets, at another vertex order -- the exact comparison decides, as it would on
    // any platform; where they can, they agree with it.
    Scene sc = Scene::grid(1, 0);
    const MTet a = sc.s.T[0];
    const MTet b = {{a[1], a[2], a[3], a[0]}};
    const MTet c = {{a[0], a[1], a[3], a[2]}};
    REQUIRE(sc.orient(a) > 0);
    // b is a turned the other way round twice: the same tet, the same shape, never below
    const int ob = sc.orient(b);
    const MTet b_pos = ob > 0 ? b : MTet{{b[0], b[1], b[3], b[2]}};
    CHECK_FALSE(Scene::below(sc.shape(a), sc.shape(b_pos)));
    CHECK_FALSE(Scene::below(sc.shape(b_pos), sc.shape(a)));
    CHECK(sc.orient(c) < 0);
    // A Kuhn tet of the unit cube: d = 1, l = 1 + 1 + 1 + 2 + 2 + 3 = 10 -- 1080000 > 1000, so
    // not below 2/100 -- and a flatter one is below it, and below the first.
    const Scene::Shape s = sc.shape(a);
    CHECK(s.d == 1);
    CHECK(s.l == 10);
    CHECK_FALSE(Scene::worse(s, s));
    Scene flat = Scene::grid(1, 0);
    flat.s.P[a[3]] = flat.s.P[a[3]] * 0.001 + flat.s.P[a[2]] * 0.999;
    REQUIRE(flat.orient(a) > 0);
    CHECK(Scene::below(flat.shape(a), s));
    CHECK(Scene::worse(flat.shape(a), s));
    CHECK_FALSE(Scene::worse(flat.shape(a), flat.shape(a)));
}

TEST_CASE("volume-ops-volume-only", "[volume_map]" + release_only)
{
    // Surface vertices collapsed far, onto the box where the sheet's boundary is, which no pair
    // keeping the surface maps: each such operation is mapped as a bijection of the volume
    // alone ("volume only"). A point may change region there -- and is in its new region for
    // the operations after -- but does not leave the volume nor lose its orientation, and comes
    // back.
    Scene sc = Scene::grid(4, 2, 1);
    sc.envelope = std::numeric_limits<double>::infinity();
    sc.start();
    random_run(sc, 1, 3000, true);
    const VolumeMap map(sc.surface_history(), sc.volume_history());
    map.build_all();
    CHECK(map.stats().failed == 0);
    CHECK(map.stats().surface_not_kept > 0);
    CHECK(kinds(map).count("volume only") > 0);
    std::vector<size_t> all(sc.first().P.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    const Checked c = check_map(sc, map, all, 500);
    CHECK(c.located == c.points);
    CHECK(c.det_positive == c.points);
    CHECK(c.moved > 0);
    CHECK(c.round_trip < 1e-9);
    CHECK(map.stats().region_changed > 0);
}

TEST_CASE("volume-ops-collapse-off-surface-no-cells", "[volume_map]")
{
    // The vertex where three tracked planes cross, collapsed into a vertex off them, one region
    // all round as in tetwild. The survivor takes its place on the surface: the surface history
    // records a move, which the surface map keeps barycentric -- a vertex on more than one curve
    // has no cell -- so the tracked faces at it are in no cell. The volume map maps the collapse
    // the other way round ("interior j->i", "move i") and leaves a point on such a face where it
    // is in it, as the surface map does. It threw "cap point on a face no cell holds" there, and
    // the points through the operation had no map (tetwild on Thingi10K 111388: 92 of 100000).
    const int n = 4, c = 2;
    const auto coord_idx = [n](const size_t v, const int k) {
        const size_t m = size_t(n + 1);
        return int(k == 0 ? v / (m * m) : k == 1 ? (v / m) % m : v % m);
    };
    bool found = false;
    for (uint32_t seed = 1; seed <= 20 && !found; ++seed) {
        CAPTURE(seed);
        Scene sc = Scene::grid(n, c, seed);
        sc.one_region = true;
        sc.envelope = 2;
        for (const MTet& t : sc.s.T) {
            for (const MFace& f : faces_of(t)) {
                for (const int k : {0, 1}) {
                    if (coord_idx(f[0], k) == c && coord_idx(f[1], k) == c &&
                        coord_idx(f[2], k) == c) {
                        sc.tracked.insert(f);
                    }
                }
            }
        }
        sc.start();
        const size_t v = sc.vertex(c, c, c);
        std::set<size_t> ring;
        for (const MTet& t : sc.s.T) {
            if (has(t, v)) ring.insert(t.begin(), t.end());
        }
        for (const size_t j : ring) {
            if (j != v && !sc.on_surface(j) && sc.collapse(v, j)) {
                found = true;
                break;
            }
        }
        if (!found) continue;
        const VolumeMap map(sc.surface_history(), sc.volume_history());
        map.build_all();
        CHECK(map.stats().failed == 0);
        CHECK(kinds(map).count("move i") > 0);
        check_all_points(sc, map, 500);
        CHECK(map.stats().through_failed == 0);
    }
    REQUIRE(found);
}

TEST_CASE("volume-surface-link-condition", "[volume_map]")
{
    // Whether a collapse keeps the tracked surface's topology (volume::surface_link_condition()),
    // which decides whether its map may keep the surface. The fan of 0 over the hexagon 1..6 is a
    // disk; without its face (0, 6, 1), an open sheet whose boundary runs through 0.
    using volume::Faces;
    using volume::surface_link_condition;
    using volume::Vid;
    Faces disk, open;
    for (Vid k = 1; k <= 6; ++k) {
        const volume::Tri f = volume::sorted(volume::Tri{{0, k, Vid(k % 6 + 1)}});
        disk.insert(f);
        if (k < 6) open.insert(f);
    }
    CHECK(surface_link_condition(disk, 0, 1)); // an edge inside the disk
    CHECK(surface_link_condition(disk, 1, 7)); // into a vertex off the surface: a move there
    CHECK(surface_link_condition(open, 0, 1)); // along the boundary
    CHECK(!surface_link_condition(open, 0, 3)); // inside, between two boundary vertices: a pinch
    // A second sheet over the edge (2, 3): collapsing 0 into 1 makes (0, 2, 3) and (1, 2, 3) one
    // face, a weld.
    Faces two = disk;
    two.insert(volume::sorted(volume::Tri{{1, 2, 3}}));
    two.insert(volume::sorted(volume::Tri{{1, 3, 8}}));
    CHECK(!surface_link_condition(two, 0, 1));
}

TEST_CASE("volume-ops-swap-decomposition", "[volume_map]")
{
    // tetwild's 3-2 flip of a sliver on the surface, one region all round: the tracked faces
    // (a,b,c) and (a,b,d) of the sliver (a,b,c,d) become (a,c,d) and (b,c,d), and the two sides
    // of the surface the swap's tets make before are one after, so the swap is mapped as an
    // exact split of (a,b) and a collapse ("swap split", then the collapse's steps).
    State st;
    st.P = {{0, 0, 0}, {1, 1, 0}, {1, 0, -0.1}, {0, 1, -0.1}, {0.5, 0.5, 1}, {0.5, 0.5, -1}};
    enum { a, b, c, d, e, f };
    st.T = {{{a, b, c, d}}, {{a, b, d, e}}, {{a, b, e, c}}, {{a, c, d, f}}, {{b, c, d, f}}};
    st.side = {0, 1, 1, 0, 0};
    for (MTet& t : st.T) {
        if (volume::orient(st.P[t[0]], st.P[t[1]], st.P[t[2]], st.P[t[3]]) < 0) {
            std::swap(t[2], t[3]);
        }
    }
    Scene sc = Scene::of(st, {{{a, b, c}}, {{a, b, d}}}, true);
    sc.start();
    const std::vector<MFace> after = {{{a, c, d}}, {{b, c, d}}};
    REQUIRE(
        sc.swap({0, 1, 2}, {{{c, d, e, a}}, {{c, d, e, b}}}, history::VolumeOp::swap_32, &after));
    const auto h = sc.surface_history();
    REQUIRE(h.edits.size() == 1);
    CHECK(h.edits[0].kind == history::EditKind::swap_edge);
    const VolumeMap map(h, sc.volume_history());
    map.build_all();
    CHECK(map.stats().failed == 0);
    CHECK(map.stats().decompositions == 1);
    const auto got = kinds(map);
    CHECK(got.count("swap split") == 1);
    const std::vector<size_t> near = {a, b, c, d};
    const Checked ck = check_map(sc, map, near, 500);
    CHECK(ck.located == ck.points);
    CHECK(ck.det_positive == ck.points);
    CHECK(ck.moved > 0);
    CHECK(ck.round_trip < 1e-9);
}

TEST_CASE("volume-map-keeps-every-given-term", "[volume_map]")
{
    // A point given with more further terms than a certified map adds by itself (8) is mapped with
    // all of them, there and back.
    const auto [sh, vh] = slanted_histories();
    const auto exact = [](const VolumePoint& p) {
        std::array<Rational, 3> x;
        for (int d = 0; d < 3; ++d) {
            x[d] = Rational(p.position[d]);
            for (const auto& t : p.tail) x[d] = x[d] + Rational(t[d]);
        }
        return x;
    };
    VolumePoint p;
    p.position = Eigen::Vector3d(0.4, 0.1, -0.3);
    for (int k = 1; k <= 12; ++k) p.tail.emplace_back(std::ldexp(1., -60 * k), 0, 0);
    for (const bool certify : {true, false}) {
        CAPTURE(certify);
        VolumeMapOptions options;
        options.certify = certify;
        const VolumeMap vm(sh, vh, options);
        const auto there = vm.to_output({p});
        REQUIRE(there.size() == 1);
        CHECK(there[0].position != p.position);
        CHECK(there[0].tail.size() == 12);
        const auto back = vm.to_input(there);
        REQUIRE(back.size() == 1);
        const auto x = exact(p), y = exact(back[0]);
        for (int d = 0; d < 3; ++d) {
            CHECK(std::abs((x[d] - y[d]).to_double()) < std::ldexp(1., -600));
        }
        CHECK(vm.stats().uncertified == 0);
    }
}

TEST_CASE("volume-map-clears-input-exact", "[volume_map]")
{
    // A caller-supplied VolumePoint::exact must be cleared when store() writes the mapped image,
    // before certify() maps the output back; otherwise certify() reads the stale input exact point.
    using R = wmtk::Rational;
    Scene sc = Scene::grid(4, 2, 3);
    sc.start();
    const size_t v = sc.vertex(2, 2, 2);
    const State before = sc.s;
    REQUIRE(sc.move(v, Eigen::Vector3d(2.05, 2.02, 2.03)));

    const VolumeMap map(sc.surface_history(), sc.volume_history());
    // Exact rational interior point in a tet incident to moved vertex v.
    history::ExactPoint q;
    int tet_side = -1;
    for (size_t ti = 0; ti < before.T.size(); ++ti) {
        const MTet& t = before.T[ti];
        if (!has(t, v)) continue;
        for (int d = 0; d < 3; ++d) {
            q[d] = (R(before.P[t[0]][d]) + R(before.P[t[1]][d]) + R(before.P[t[2]][d]) +
                    R(7) * R(before.P[t[3]][d])) /
                   R(10);
        }
        tet_side = before.side[ti];
        break;
    }
    REQUIRE(tet_side >= 0);
    VolumePoint vp;
    vp.position = Eigen::Vector3d(q[0].to_double(), q[1].to_double(), q[2].to_double());
    vp.lo = Eigen::Vector3d(
        (q[0] - R(vp.position[0])).to_double(),
        (q[1] - R(vp.position[1])).to_double(),
        (q[2] - R(vp.position[2])).to_double());
    vp.tail = {vp.lo};
    vp.exact = std::make_shared<history::ExactPoint>(q);
    const auto reg = map.region_of(sc.tags_of(tet_side));
    REQUIRE(reg);
    vp.region = *reg;

    const auto out = map.to_output({vp});
    REQUIRE((out[0].position - vp.position).norm() > 1e-4);
    CHECK(map.stats().uncertified == 0);
    CHECK(out[0].tail.size() <= 1);
    const auto back = map.to_input(out);
    CHECK(map.stats().uncertified == 0);
    CHECK((back[0].position - vp.position).norm() < 1e-14);
}

TEST_CASE("volume-map-exact-fallback-on-slanted-outer-face", "[volume_map]")
{
    // On an unboxed slanted outer face, coordinate-wise rounding in store() can pull a mapped
    // point ~2^-53K outside the mesh into vacuum, causing certify() and round-trip to miss the
    // outer operation. Keeping VolumePoint::exact when coordinate-wise rounding fails to return
    // preserves exact invertibility without adding any tolerance.
    using R = wmtk::Rational;
    std::vector<Eigen::Vector3d> P = {
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.3},
        {0.0, 1.0, 0.7},
        {0.2, 0.2, 1.5},
    };
    const std::array<size_t, 4> tet{{0, 1, 2, 3}};
    std::vector<std::array<size_t, 3>> faces = {{{0, 1, 2}}, {{0, 3, 1}}, {{1, 3, 2}}, {{2, 3, 0}}};
    history::TrackedSurfaceRecorder srec(
        faces,
        [&](size_t v) { return P[v]; },
        [](const std::array<size_t, 3>& f) { return f; });
    history::VolumeRecorder vrec;

    auto capture = [&]() {
        history::VolumeCapture c;
        c.tets = {tet};
        c.tags = {{1}};
        c.vertices = {0, 1, 2, 3};
        c.positions = P;
        c.surface = srec.vertex_ids(c.vertices);
        return c;
    };

    const history::VolumeCapture before = capture();
    const std::vector<Eigen::Vector3d> P0 = P;
    P[0] = Eigen::Vector3d(0.05, 0.03, -0.04);
    history::TrackedSurfaceRecorder::Change ch;
    ch.kind = history::EditKind::move_vertices;
    ch.written = {0};
    const auto edits = srec.commit(std::move(ch));
    vrec.commit(history::VolumeOp::smooth, edits, {0}, before, capture());

    const auto sh = srec.history();
    history::VolumeHistory vh = vrec.history();
    vh.surface = history::surface_key(sh);
    const VolumeMap map(sh, vh);

    // Sample 15 exact rational points on the slanted outer face (0, 1, 2).
    std::vector<VolumePoint> pts;
    std::vector<history::ExactPoint> qs;
    for (int i0 = 1; i0 <= 5; ++i0) {
        for (int i1 = 1; i1 <= 6 - i0; ++i1) {
            const int i2 = 7 - i0 - i1;
            history::ExactPoint q;
            for (int d = 0; d < 3; ++d) {
                q[d] = (R(i0) * R(P0[0][d]) + R(i1) * R(P0[1][d]) + R(i2) * R(P0[2][d])) / R(7);
            }
            VolumePoint vp;
            vp.position = Eigen::Vector3d(q[0].to_double(), q[1].to_double(), q[2].to_double());
            vp.lo = Eigen::Vector3d(
                (q[0] - R(vp.position[0])).to_double(),
                (q[1] - R(vp.position[1])).to_double(),
                (q[2] - R(vp.position[2])).to_double());
            vp.tail = {vp.lo};
            vp.exact = std::make_shared<history::ExactPoint>(q);
            vp.region = 0;
            pts.push_back(vp);
            qs.push_back(q);
        }
    }

    const auto out = map.to_output(pts);
    CHECK(map.stats().uncertified == 0);
    size_t n_exact = 0;
    for (const auto& p : out) {
        if (p.exact) ++n_exact;
    }
    CHECK(n_exact > 0);
    const auto back = map.to_input(out);
    CHECK(map.stats().uncertified == 0);
    for (size_t i = 0; i < pts.size(); ++i) {
        CHECK((back[i].position - pts[i].position).norm() < 1e-14);
    }
}

TEST_CASE("volume-map-uncollapse-fallback-on-two-star-collapse", "[volume_map]")
{
    // A 2-material unboxed collapse (15 tets, 14 vertices, modeled on a non-convex outer/interface
    // intersection edge collapse): vertex 13 has only one triangle on the material interface, so
    // SurfaceMap expands the collapse across both stars (star_cells == false). On material 0, the
    // 12-tet pre-collapse union has an empty real kernel, no common vertex (spherical/bowl fail),
    // and internal chords (convex inverts a tet). Un-collapsing the post-collapse cone embedding
    // produces a valid star-shaped embedding matching SurfaceMap on every tracked face.
    using R = wmtk::Rational;
    const std::vector<Eigen::Vector3d> P0 = {
        {6.77081, -71.1429, 1.05168},
        {13.0308, -74.2286, 4.37236},
        {15.8835, -67.8647, 0.000639457},
        {12.2292, -70.5427, 7.94003},
        {16.0428, -70.6134, 4.37236},
        {17.7677, -67.3704, 7.36618},
        {20.0222, -70.5563, 3.40346},
        {24.8799, -63.3477, 0.000639457},
        {21.9422, -73.9387, 2.01741},
        {23.8159, -70.8249, 0.000639457},
        {7.75894, -70.8605, 5.42748},
        {13.0317, -75.7446, 2.38324},
        {16.0476, -67.8217, 0.642042},
        {16.4095, -68.2068, 0.433096},
    };
    const std::vector<std::array<size_t, 4>> tets_before = {
        {0, 2, 12, 11},
        {0, 10, 11, 12},
        {10, 1, 11, 12},
        {10, 1, 12, 3},
        {2, 11, 13, 12},
        {1, 11, 12, 13},
        {1, 3, 13, 12},
        {1, 3, 4, 13},
        {3, 4, 13, 12},
        {3, 4, 12, 5},
        {4, 5, 13, 12},
        {4, 5, 6, 13},
        {5, 6, 13, 7},
        {6, 8, 13, 9},
        {6, 7, 9, 13},
    };
    const std::vector<int64_t> tags_before = {1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const std::vector<std::array<size_t, 3>> tracked_faces = {
        {0, 2, 12},
        {0, 10, 12},
        {10, 3, 12},
        {1, 4, 13},
        {1, 11, 13},
        {2, 11, 13},
        {2, 12, 13},
        {3, 5, 12},
        {4, 6, 13},
        {5, 7, 13},
        {5, 12, 13},
        {6, 8, 13},
        {7, 9, 13},
        {8, 9, 13},
        {10, 12, 11},
        {11, 12, 13},
    };

    history::TrackedSurfaceRecorder srec(
        tracked_faces,
        [&](size_t v) { return P0[v]; },
        [](const std::array<size_t, 3>& f) { return f; });
    history::VolumeRecorder vrec;

    auto capture_tets = [&](const std::vector<std::array<size_t, 4>>& ts,
                            const std::vector<int64_t>& tgs) {
        history::VolumeCapture c;
        c.tets = ts;
        for (int64_t tg : tgs) c.tags.push_back({tg});
        c.vertices.resize(P0.size());
        for (size_t v = 0; v < P0.size(); ++v) c.vertices[v] = v;
        c.positions = P0;
        c.surface = srec.vertex_ids(c.vertices);
        return c;
    };

    const history::VolumeCapture before = capture_tets(tets_before, tags_before);

    // Collapse edge (13 -> 12): drop tets containing both 13 and 12, rename 13 -> 12.
    std::vector<std::array<size_t, 4>> tets_after;
    std::vector<int64_t> tags_after;
    for (size_t ti = 0; ti < tets_before.size(); ++ti) {
        const auto& t = tets_before[ti];
        const bool has_i = std::find(t.begin(), t.end(), size_t(13)) != t.end();
        const bool has_j = std::find(t.begin(), t.end(), size_t(12)) != t.end();
        if (has_i && has_j) continue;
        auto nt = t;
        for (size_t& v : nt) {
            if (v == 13) v = 12;
        }
        tets_after.push_back(nt);
        tags_after.push_back(tags_before[ti]);
    }
    history::TrackedSurfaceRecorder::Change ch;
    ch.kind = history::EditKind::collapse_edge;
    ch.v = {13, 12};
    ch.before = tracked_faces;
    for (const auto& f : tracked_faces) {
        const bool has_i = std::find(f.begin(), f.end(), size_t(13)) != f.end();
        const bool has_j = std::find(f.begin(), f.end(), size_t(12)) != f.end();
        if (has_i && has_j) continue;
        auto nf = f;
        for (size_t& v : nf) {
            if (v == 13) v = 12;
        }
        ch.after.push_back(nf);
    }
    const auto edits = srec.commit(std::move(ch));
    vrec.commit(
        history::VolumeOp::collapse,
        edits,
        {13, 12},
        before,
        capture_tets(tets_after, tags_after));

    const auto sh = srec.history();
    history::VolumeHistory vh = vrec.history();
    vh.surface = history::surface_key(sh);

    const VolumeMap map(sh, vh);
    map.build_all();
    const auto st = map.stats();
    CHECK(st.built == 1);
    CHECK(st.failed == 0);
    CHECK(st.surface_not_kept == 0);
    CHECK(st.fallback_uncollapse == 1);
    CHECK(st.fallback_pair_uncollapse == 1);

    // Check exact agreement with SurfaceMap(CollapsePatch::removed_star) on every tracked face.
    SurfaceMapOptions sm_opts;
    sm_opts.collapse_patch = CollapsePatch::removed_star;
    const SurfaceMap sm(sh, sm_opts);
    REQUIRE(sm.build_warnings().total() == 0);

    std::vector<SurfacePoint> spts;
    std::vector<VolumePoint> vpts;
    const std::array<std::array<int, 3>, 4> bary_num = {
        {{{1, 1, 1}}, {{4, 1, 1}}, {{1, 4, 1}}, {{1, 1, 4}}}};
    const std::array<int, 4> bary_den = {{3, 6, 6, 6}};
    // Find region(s) adjacent to each tracked face.
    for (size_t fi = 0; fi < sh.faces.size(); ++fi) {
        const auto& sf = sh.faces[fi];
        std::array<Eigen::Vector3d, 3> fc = {
            {sh.vertices[sf[0]], sh.vertices[sf[1]], sh.vertices[sf[2]]}};
        // Match sh.faces[fi] to mesh vertex indices via position to find adjacent regions.
        std::array<size_t, 3> mv;
        for (int c = 0; c < 3; ++c) {
            size_t best = 0;
            double bd = std::numeric_limits<double>::infinity();
            for (size_t v = 0; v < P0.size(); ++v) {
                const double d = (P0[v] - fc[c]).norm();
                if (d < bd) {
                    bd = d;
                    best = v;
                }
            }
            REQUIRE(bd == 0.0);
            mv[c] = best;
        }
        std::sort(mv.begin(), mv.end());
        std::vector<uint32_t> adj_regs;
        for (size_t ti = 0; ti < tets_before.size(); ++ti) {
            int cnt = 0;
            for (size_t v : tets_before[ti]) {
                if (v == mv[0] || v == mv[1] || v == mv[2]) ++cnt;
            }
            if (cnt == 3) {
                const auto reg = map.region_of({tags_before[ti]});
                REQUIRE(reg.has_value());
                adj_regs.push_back(*reg);
            }
        }
        REQUIRE(!adj_regs.empty());
        for (size_t bi = 0; bi < bary_num.size(); ++bi) {
            const auto& bn = bary_num[bi];
            const int bd = bary_den[bi];
            history::ExactPoint q;
            for (int d = 0; d < 3; ++d) {
                q[d] = (R(bn[0]) * R(fc[0][d]) + R(bn[1]) * R(fc[1][d]) + R(bn[2]) * R(fc[2][d])) /
                       R(bd);
            }
            for (uint32_t reg : adj_regs) {
                spts.push_back(SurfacePoint{
                    uint64_t(fi),
                    Eigen::Vector3d(double(bn[0]) / bd, double(bn[1]) / bd, double(bn[2]) / bd)});
                VolumePoint vp;
                vp.position = Eigen::Vector3d(q[0].to_double(), q[1].to_double(), q[2].to_double());
                vp.lo = Eigen::Vector3d(
                    (q[0] - R(vp.position[0])).to_double(),
                    (q[1] - R(vp.position[1])).to_double(),
                    (q[2] - R(vp.position[2])).to_double());
                vp.tail = {vp.lo};
                vp.exact = std::make_shared<history::ExactPoint>(q);
                vp.region = reg;
                vpts.push_back(vp);
            }
        }
    }

    MapWarnings sm_w;
    const auto sm_out = sm.to_output(spts, &sm_w);
    CHECK(sm_w.total() == 0);
    const auto vm_out = map.to_output(vpts);
    CHECK(map.stats().uncertified == 0);

    history::Replay rp(sh);
    for (const auto& ed : sh.edits) rp.apply(ed);
    for (size_t k = 0; k < spts.size(); ++k) {
        REQUIRE(sm_out[k].face < rp.faces().size());
        const auto& of = rp.faces()[sm_out[k].face];
        const Eigen::Vector3d sm_pos = sm_out[k].bary[0] * rp.vertices()[of[0]] +
                                       sm_out[k].bary[1] * rp.vertices()[of[1]] +
                                       sm_out[k].bary[2] * rp.vertices()[of[2]];
        CHECK((vm_out[k].position - sm_pos).norm() < 1e-13);
    }
    const auto vm_back = map.to_input(vm_out);
    CHECK(map.stats().uncertified == 0);
    for (size_t k = 0; k < vpts.size(); ++k) {
        CHECK((vm_back[k].position - vpts[k].position).norm() < 1e-13);
    }

    // Check interior points in both regions (mat 0 and mat 1) round-trip cleanly and keep region.
    std::vector<VolumePoint> ipts;
    for (size_t ti = 0; ti < tets_before.size(); ++ti) {
        const auto& t = tets_before[ti];
        const Eigen::Vector3d c = 0.25 * (P0[t[0]] + P0[t[1]] + P0[t[2]] + P0[t[3]]);
        VolumePoint vp;
        vp.position = c;
        vp.region = *map.region_of({tags_before[ti]});
        ipts.push_back(vp);
    }
    const auto i_out = map.to_output(ipts);
    CHECK(map.stats().uncertified == 0);
    const auto i_back = map.to_input(i_out);
    CHECK(map.stats().uncertified == 0);
    for (size_t k = 0; k < ipts.size(); ++k) {
        CHECK(i_out[k].region == ipts[k].region);
        CHECK((i_back[k].position - ipts[k].position).norm() < 1e-13);
    }
}

TEST_CASE("volume-map-exact-input-without-tail-starts-at-level-1", "[volume_map]")
{
    // A caller passing VolumePoint::exact with an empty tail on a slanted outer face must start at
    // level >= 1 (K >= 2) rather than level 0 (K = 0), so certify() does not accept a plain-double
    // output lying slightly outside the slanted face via double-precision locate slack.
    using R = wmtk::Rational;
    std::vector<Eigen::Vector3d> P = {
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.3},
        {0.0, 1.0, 0.7},
        {0.2, 0.2, 1.5},
    };
    const std::array<size_t, 4> tet{{0, 1, 2, 3}};
    std::vector<std::array<size_t, 3>> faces = {{{0, 1, 2}}, {{0, 3, 1}}, {{1, 3, 2}}, {{2, 3, 0}}};
    history::TrackedSurfaceRecorder srec(
        faces,
        [&](size_t v) { return P[v]; },
        [](const std::array<size_t, 3>& f) { return f; });
    history::VolumeRecorder vrec;

    auto capture = [&]() {
        history::VolumeCapture c;
        c.tets = {tet};
        c.tags = {{1}};
        c.vertices = {0, 1, 2, 3};
        c.positions = P;
        c.surface = srec.vertex_ids(c.vertices);
        return c;
    };

    const history::VolumeCapture before = capture();
    const std::vector<Eigen::Vector3d> P0 = P;
    P[0] = Eigen::Vector3d(0.05, 0.03, -0.04);
    history::TrackedSurfaceRecorder::Change ch;
    ch.kind = history::EditKind::move_vertices;
    ch.written = {0};
    const auto edits = srec.commit(std::move(ch));
    vrec.commit(history::VolumeOp::smooth, edits, {0}, before, capture());

    const auto sh = srec.history();
    history::VolumeHistory vh = vrec.history();
    vh.surface = history::surface_key(sh);
    const VolumeMap map(sh, vh);

    // Exact signed volume helper for checking whether an output point lies on/inside the tet.
    const auto exact_of_pt = [](const VolumePoint& p) {
        if (p.exact) return *p.exact;
        history::ExactPoint q{{R(p.position[0]), R(p.position[1]), R(p.position[2])}};
        for (const auto& t : p.tail) {
            for (int d = 0; d < 3; ++d) q[d] = q[d] + R(t[d]);
        }
        return q;
    };
    const auto orient3d_q = [](const history::ExactPoint& a,
                               const history::ExactPoint& b,
                               const history::ExactPoint& c,
                               const history::ExactPoint& d) {
        const R x1 = a[0] - d[0], y1 = a[1] - d[1], z1 = a[2] - d[2];
        const R x2 = b[0] - d[0], y2 = b[1] - d[1], z2 = b[2] - d[2];
        const R x3 = c[0] - d[0], y3 = c[1] - d[1], z3 = c[2] - d[2];
        return x1 * (y2 * z3 - y3 * z2) - y1 * (x2 * z3 - x3 * z2) + z1 * (x2 * y3 - x3 * y2);
    };
    std::array<history::ExactPoint, 4> Pout;
    for (int k = 0; k < 4; ++k) Pout[k] = {R(P[k][0]), R(P[k][1]), R(P[k][2])};
    const R vol = orient3d_q(Pout[0], Pout[1], Pout[2], Pout[3]);
    REQUIRE(vol.get_sign() != 0);

    // Same 15 exact rational points on the slanted outer face (0, 1, 2), but with empty tail/lo.
    std::vector<VolumePoint> pts;
    for (int i0 = 1; i0 <= 5; ++i0) {
        for (int i1 = 1; i1 <= 6 - i0; ++i1) {
            const int i2 = 7 - i0 - i1;
            history::ExactPoint q;
            for (int d = 0; d < 3; ++d) {
                q[d] = (R(i0) * R(P0[0][d]) + R(i1) * R(P0[1][d]) + R(i2) * R(P0[2][d])) / R(7);
            }
            VolumePoint vp;
            vp.position = Eigen::Vector3d(q[0].to_double(), q[1].to_double(), q[2].to_double());
            vp.exact = std::make_shared<history::ExactPoint>(q);
            vp.region = 0;
            pts.push_back(vp);
        }
    }

    const auto out = map.to_output(pts);
    CHECK(map.stats().uncertified == 0);
    size_t n_exact = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i].exact) ++n_exact;
        const history::ExactPoint y = exact_of_pt(out[i]);
        const R s3 = orient3d_q(Pout[0], Pout[1], Pout[2], y);
        CHECK((s3 * vol).get_sign() >= 0);
    }
    CHECK(n_exact > 0);
    const auto back = map.to_input(out);
    CHECK(map.stats().uncertified == 0);
    for (size_t i = 0; i < pts.size(); ++i) {
        CHECK((back[i].position - pts[i].position).norm() < 1e-14);
    }
}
