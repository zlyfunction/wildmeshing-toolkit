// Surfaces through volume maps (VolumeMap::surfaces_to_output / surfaces_to_input): planes and
// arrangements of planes cut by the random operations of test_volume_ops.cpp's scenes. Every
// output triangle must be the exact image of a piece of the input: its corners and its centroid
// go back, by the point map, onto the plane they came from; the pieces of a sheet tile its input
// once, the same way round; the sheets are watertight, no corner inside another triangle's edge;
// and mapping the output back returns the input planes.

#include <string>

#ifdef NDEBUG
const std::string release_only = "";
#else
const std::string release_only = "[.]";
#endif

#include "volume_scene.hpp"
#include "volume_surface_checks.hpp"

#include <wmtk/components/tracking/VolumeMap.hpp>

#include <cstdlib>
#include <fstream>
#include <unordered_map>

using namespace volume_surface_checks;


TEST_CASE("volume-surfaces-plane-one-op", "[volume_surfaces]")
{
    // A short run on a small grid, a plane through it: its pieces are the exact images.
    Scene sc = Scene::grid(3, 1, 3);
    sc.start();
    const auto done = random_run(sc, 3, 60);
    REQUIRE(done[0] + done[1] + done[2] > 0);
    const VolumeMap map(sc.surface_history(), sc.volume_history(), judge_options());
    for (const Plane& p : {Plane{2, 0.75}, Plane{0, 1.5}, Plane{1, 1.25}}) {
        const std::vector<Plane> planes = {p};
        const auto in = planes_in_box(planes, 0, 3, false);
        VolumeSurfaceStats st;
        const auto out = map.surfaces_to_output(in, &st);
        CAPTURE(p.axis, p.value);
        require_clean(check_surface(map, in, out, planes, 0, 3), st);
        VolumeSurfaceStats sb;
        const auto back = map.surfaces_to_input(out, &sb);
        const auto vback = map.to_input(out.vertices);
        double v_worst = 0;
        for (const auto& t : out.triangles) {
            for (const uint32_t v : t.v) {
                v_worst = std::max(v_worst, std::abs(vback[v].position[planes[t.sheet].axis] - planes[t.sheet].value));
            }
        }
        CAPTURE(sb.ops_failed, sb.inconsistent_vertices, sb.ops_touched, v_worst);
        CHECK(round_trip_off(back, planes) < 1e-13);
    }
}

TEST_CASE("volume-surfaces-random-ops", "[volume_surfaces]" + release_only)
{
    // Random operations (collapses with chords, 4-4 swaps, moves) on a grid cut by z = 2, one
    // region and two; one plane, three orthogonal planes as independent sheets, and the same
    // three as one conforming arrangement (shared seam edges and triple point).
    for (const bool one_region : {false, true}) {
        for (const uint32_t seed : {1u, 2u}) {
            Scene sc = Scene::grid(4, 2, seed);
            sc.one_region = one_region;
            sc.start();
            random_run(sc, seed, 600);
            const VolumeMap map(sc.surface_history(), sc.volume_history(), judge_options());
            const std::vector<std::vector<Plane>> cases = {
                {{2, 2.375}},
                {{0, 1.625}, {1, 2.125}, {2, 1.875}},
            };
            for (const auto& planes : cases) {
                for (const bool conforming : {false, true}) {
                    if (planes.size() == 1 && conforming) continue;
                    CAPTURE(one_region, seed, planes.size(), conforming);
                    const auto in = planes_in_box(planes, 0, 4, conforming);
                    VolumeSurfaceStats st;
                    const auto out = map.surfaces_to_output(in, &st);
                    const auto c = check_surface(map, in, out, planes, 0, 4);
                    require_clean(c, st);
                    if (conforming) CHECK(c.seam_edges > 0);
                    VolumeSurfaceStats sb;
                    const auto back = map.surfaces_to_input(out, &sb);
                    CHECK(sb.ops_failed == 0);
                    CHECK(round_trip_off(back, planes) < 1e-13);
                }
            }
        }
    }
}

TEST_CASE("volume-surfaces-random-one", "[.volume-surfaces-one]")
{
    // For diagnosis: one case of volume-surfaces-random-ops (env: VS_SEED, VS_ONE_REGION, VS_OPS).
    const uint32_t seed = std::getenv("VS_SEED") ? uint32_t(std::atoi(std::getenv("VS_SEED"))) : 1u;
    const bool one_region = std::getenv("VS_ONE_REGION") != nullptr;
    const int ops = std::getenv("VS_OPS") ? std::atoi(std::getenv("VS_OPS")) : 600;
    Scene sc = Scene::grid(4, 2, seed);
    sc.one_region = one_region;
    sc.start();
    random_run(sc, seed, ops);
    const VolumeMap map(sc.surface_history(), sc.volume_history(), judge_options());
    const std::vector<Plane> planes = {{2, 2.375}};
    const auto in = planes_in_box(planes, 0, 4, false);
    VolumeSurfaceStats st;
    const auto out = map.surfaces_to_output(in, &st);
    WARN("map seconds " << st.seconds << " polygons " << st.polygons_out << " vertices " << st.vertices_out);
    if (const char* dump = std::getenv("VS_DUMP")) {
        std::ofstream f(dump);
        f.precision(17);
        for (const auto& p : out.vertices) {
            f << "v " << p.position[0] << " " << p.position[1] << " " << p.position[2];
            for (const auto& t : p.tail) f << " " << t[0] << " " << t[1] << " " << t[2];
            f << "\n";
        }
        for (const auto& t : out.triangles) f << "f " << t.v[0] << " " << t.v[1] << " " << t.v[2] << " " << t.sheet << " -1\n";
    }
    require_clean(check_surface(map, in, out, planes, 0, 4), st);
}
