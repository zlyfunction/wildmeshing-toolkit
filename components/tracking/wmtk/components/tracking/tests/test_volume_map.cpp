#include <wmtk/components/tracking/VolumeMap.hpp>
#include <wmtk/components/tracking/tracking.hpp>
#include <wmtk/components/tracking/volume_geometry.hpp>
#include <wmtk/components/tracking/volume_io.hpp>
#include <wmtk/history/VolumeHistory.hpp>
#include <wmtk/io/mesh_io.hpp>
#include <wmtk/utils/io.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <atomic>
#include <thread>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>

using namespace wmtk;
using namespace wmtk::components::tracking;

TEST_CASE("volume-history-save-load", "[volume_map]")
{
    history::VolumeHistory h;
    h.regions = {{}, {0}, {0, 3}};
    h.surface_edit_offset = 2;
    history::VolumeEdit e;
    e.op = history::VolumeOp::collapse;
    e.first_edit = 7;
    e.n_edits = 1;
    e.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}};
    e.surface_before = {0, 1, history::kNoVertex, 2, 3};
    e.surface_after = {history::kNoVertex, 1, history::kNoVertex, 2, 3};
    e.moved = {{1, Eigen::Vector3d(0.5, 0, 0)}};
    e.tets = {{{0, 1, 2, 3}}, {{1, 2, 3, 4}}};
    e.regions = {1, 2};
    e.removed = {0};
    e.added = {{{4, 2, 1, 3}}};
    e.added_regions = {1};
    e.op_vertices = {0, 1};
    h.edits.push_back(e);
    const auto path = (std::filesystem::temp_directory_path() /
                       ("wmtk_volume_history_" + std::to_string(std::random_device{}()) + ".vol"))
                          .string();
    h.save(path);
    const auto g = history::VolumeHistory::load(path);
    std::filesystem::remove(path);
    CHECK(g.regions == h.regions);
    CHECK(g.surface_edit_offset == 2);
    REQUIRE(g.edits.size() == 1);
    const auto& f = g.edits[0];
    CHECK(f.op == e.op);
    CHECK(f.first_edit == 7);
    CHECK(f.positions == e.positions);
    CHECK(f.surface_before == e.surface_before);
    CHECK(f.surface_after == e.surface_after);
    CHECK(f.moved == e.moved);
    CHECK(f.tets == e.tets);
    CHECK(f.regions == e.regions);
    CHECK(f.removed == e.removed);
    CHECK(f.added == e.added);
    CHECK(f.added_regions == e.added_regions);
    CHECK(f.op_vertices == e.op_vertices);
    std::vector<uint32_t> ra;
    const auto after = f.tets_after(&ra);
    CHECK(after.size() == 2);
    CHECK(ra == std::vector<uint32_t>{2, 1});
    CHECK(f.positions_after()[1] == Eigen::Vector3d(0.5, 0, 0));
}

TEST_CASE("volume-history-low-parts", "[volume_map]")
{
    // Version 3: positions with low parts (VolumeEdit::positions_lo, moved_lo), the exact
    // positions of vertices not rounded yet to 106 bits, written only where nonzero.
    history::VolumeHistory h;
    h.regions = {{}};
    history::VolumeEdit e;
    e.op = history::VolumeOp::smooth;
    e.first_edit = 0;
    e.n_edits = 1;
    e.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    e.positions_lo = {
        Eigen::Vector3d::Zero(),
        Eigen::Vector3d(1e-17, 0, 0),
        Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0, 0, -2e-18)};
    e.surface_before.assign(4, history::kNoVertex);
    e.surface_after = e.surface_before;
    e.moved = {{0, Eigen::Vector3d(0.1, 0.1, 0.1)}};
    e.moved_lo = {Eigen::Vector3d(3e-18, 0, 0)};
    e.tets = {{{0, 1, 2, 3}}};
    e.regions = {0};
    e.op_vertices = {0};
    h.edits.push_back(e);
    // A second edit at the same vertices: their positions are known, low parts included.
    history::VolumeEdit e2 = e;
    e2.first_edit = 1;
    e2.positions[0] = Eigen::Vector3d(0.1, 0.1, 0.1);
    e2.positions_lo[0] = Eigen::Vector3d(3e-18, 0, 0);
    e2.moved = {{0, Eigen::Vector3d(0.2, 0.1, 0.1)}};
    e2.moved_lo.clear();
    h.edits.push_back(e2);
    const auto bytes = h.to_bytes();
    const auto g = history::VolumeHistory::from_bytes(bytes);
    REQUIRE(g.edits.size() == 2);
    CHECK(g.edits[0].positions_lo == e.positions_lo);
    CHECK(g.edits[0].moved_lo == e.moved_lo);
    CHECK(g.edits[1].positions_lo == e2.positions_lo);
    CHECK(g.edits[1].moved_lo.empty());
    CHECK(g.edits[1].positions_after_lo()[0] == Eigen::Vector3d::Zero());
    CHECK(g.to_bytes() == bytes);
}

TEST_CASE("volume-history-exact-positions", "[volume_map]")
{
    // Exact positions -- an application's vertices not rounded yet -- are kept through the bytes,
    // before and where a vertex moves, written again only when they change; version 2 bytes,
    // which have none, are read still.
    using R = wmtk::Rational;
    const auto q = [](int n, int d) { return R(double(n)) / R(double(d)); };
    history::VolumeHistory h;
    h.regions = {{}};
    history::VolumeEdit e;
    e.op = history::VolumeOp::collapse;
    e.first_edit = 0;
    e.n_edits = 1;
    e.vertices = {10, 11, 12, 13, 14};
    const history::ExactPoint third = {{q(1, 3), q(-2, 7), q(5, 11)}};
    const history::ExactPoint big = {
        {q(123456789, 1000003) * q(987654321, 1000033), R(0.), q(-1, 1)}};
    e.positions = {
        {third[0].to_double(), third[1].to_double(), third[2].to_double()},
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1},
        {1, 1, 1}};
    e.exact[0] = third;
    e.surface_before = {0, 1, 2, 3, 4};
    e.surface_after = {history::kNoVertex, 1, 2, 3, 4};
    e.tets = {{{0, 1, 2, 3}}, {{1, 2, 3, 4}}};
    e.regions = {0, 0};
    e.op_vertices = {0, 1};
    e.removed = {0};
    h.edits.push_back(e);
    // the same vertices again: vertex 0's exact position unchanged (not written again), vertex 4
    // moved to an exact one
    history::VolumeEdit m;
    m.op = history::VolumeOp::smooth;
    m.first_edit = 1;
    m.n_edits = 1;
    m.vertices = e.vertices;
    m.positions = e.positions;
    m.exact = e.exact;
    m.surface_before = {0, 1, 2, 3, 4};
    m.surface_after = m.surface_before;
    m.moved = {{4, Eigen::Vector3d(big[0].to_double(), 0, -1)}};
    m.moved_exact[4] = big;
    m.tets = e.tets;
    m.regions = e.regions;
    m.op_vertices = {4};
    h.edits.push_back(m);
    const auto g = history::VolumeHistory::from_bytes(h.to_bytes());
    REQUIRE(g.edits.size() == 2);
    const auto same = [](const history::ExactPoint& a, const history::ExactPoint& b) {
        return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    };
    for (size_t k = 0; k < 2; ++k) {
        const auto& f = g.edits[k];
        REQUIRE(f.exact.size() == 1);
        CHECK(same(f.exact.at(0), third));
        CHECK(f.has_exact());
        CHECK(same(f.exact_positions()[0], third));
        CHECK(same(f.exact_positions()[1], {{R(1.), R(0.), R(0.)}}));
    }
    REQUIRE(g.edits[1].moved_exact.size() == 1);
    CHECK(same(g.edits[1].moved_exact.at(4), big));
    CHECK(same(g.edits[1].exact_positions_after()[4], big));
    CHECK(g.edits[0].moved_exact.empty());

    // version 2: no exact positions, no byte per moved vertex
    history::VolumeHistory old = h;
    for (auto& x : old.edits) {
        x.exact.clear();
        x.moved_exact.clear();
        x.moved.clear();
    }
    std::vector<uint8_t> bytes = old.to_bytes();
    const uint32_t v2 = 2;
    std::memcpy(bytes.data() + 8, &v2, sizeof(v2));
    const auto o = history::VolumeHistory::from_bytes(bytes);
    REQUIRE(o.edits.size() == 2);
    CHECK_FALSE(o.edits[0].has_exact());
    CHECK(o.edits[1].positions == old.edits[1].positions);
    // a version 2 file with flag 8 is damaged
    std::vector<uint8_t> v3 = h.to_bytes();
    std::memcpy(v3.data() + 8, &v2, sizeof(v2));
    CHECK_THROWS_AS(history::VolumeHistory::from_bytes(v3), std::runtime_error);
}

TEST_CASE("volume-history-v4-low-parts", "[volume_map]")
{
    // Version 4: an exact position 106 bits hold is stored as its double's low part (24 bytes),
    // any other as rationals; version 3 (low parts only, the double-double branch's) is read
    // still. round_exact_to_dd() rounds exact positions to 106 bits where every tet they are in
    // stays turned the same way, and keeps the rational of one that would flatten a tet.
    using R = wmtk::Rational;
    const auto same = [](const history::ExactPoint& a, const history::ExactPoint& b) {
        return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    };
    const auto dd_point = [](const Eigen::Vector3d& p, const Eigen::Vector3d& lo) {
        return history::ExactPoint{{R(p[0]) + R(lo[0]), R(p[1]) + R(lo[1]), R(p[2]) + R(lo[2])}};
    };
    const auto make = [](const std::vector<Eigen::Vector3d>& P) {
        history::VolumeHistory h;
        h.regions = {{}};
        history::VolumeEdit e;
        e.op = history::VolumeOp::smooth;
        e.first_edit = 0;
        e.n_edits = 1;
        e.vertices = {0, 1, 2, 3, 4};
        e.positions = P;
        e.surface_before = {0, 1, 2, 3, 4};
        e.surface_after = e.surface_before;
        e.tets = {{{0, 1, 2, 3}}, {{1, 2, 3, 4}}};
        e.regions = {0, 0};
        e.op_vertices = {4};
        h.edits.push_back(e);
        return h;
    };
    const std::vector<Eigen::Vector3d> P =
        {{0.25, 0.25, 0.25}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}};
    {
        // a low part and a rational, through the bytes exactly
        history::VolumeHistory h = make(P);
        const Eigen::Vector3d lo(0x1p-60, -0x1p-61, 0x1p-62);
        h.edits[0].exact[0] = dd_point(P[0], lo);
        h.edits[0].moved = {{4, Eigen::Vector3d(1, 1, 1.5)}};
        h.edits[0].moved_exact[4] = {{R(1.), R(1.), R(1.5) + R(1.) / R(3.) * R(0x1p-60)}};
        const auto g = history::VolumeHistory::from_bytes(h.to_bytes());
        CHECK(same(g.edits[0].exact.at(0), h.edits[0].exact.at(0)));
        CHECK(same(g.edits[0].moved_exact.at(4), h.edits[0].moved_exact.at(4)));
    }
    {
        // version 3: low parts only (flag 8 as in version 4); no moved vertex here, whose tag
        // differs
        history::VolumeHistory h = make(P);
        const Eigen::Vector3d lo(0x1p-58, 0, -0x1p-57);
        h.edits[0].exact[0] = dd_point(P[0], lo);
        std::vector<uint8_t> bytes = h.to_bytes();
        const uint32_t v3 = 3;
        std::memcpy(bytes.data() + 8, &v3, sizeof(v3));
        const auto g = history::VolumeHistory::from_bytes(bytes);
        CHECK(same(g.edits[0].exact.at(0), h.edits[0].exact.at(0)));
        // a rational (flag 16) in a version 3 file is damaged
        history::VolumeHistory q = make(P);
        q.edits[0].exact[0] = {{R(1.) / R(3.), R(0.25), R(0.25)}};
        std::vector<uint8_t> b16 = q.to_bytes();
        std::memcpy(b16.data() + 8, &v3, sizeof(v3));
        CHECK_THROWS_AS(history::VolumeHistory::from_bytes(b16), std::runtime_error);
    }
    {
        // rounding: a third in a well-shaped tet goes to 106 bits; a vertex an exact distance of
        // 2^-120 off the plane of three others, where 106 bits would make the tet flat, keeps its
        // rational
        history::VolumeHistory h = make(P);
        const R third = R(1.) / R(3.);
        h.edits[0].exact[0] = {{R(0.25) + third * R(0x1p-55), R(0.25), R(0.25)}};
        // vertex 4 near the plane x + y + z = 1 of vertices 1, 2, 3, on the side it is on
        std::vector<Eigen::Vector3d> Q = P;
        Q[4] = Eigen::Vector3d(1. / 3, 1. / 3, 1. / 3);
        h.edits[0].positions = Q;
        const R t3 = R(1.) / R(3.);
        h.edits[0].exact[4] = {{t3, t3, t3 + R(0x1p-120)}};
        const size_t kept = history::round_exact_to_dd(h);
        CHECK(kept == 1);
        REQUIRE(h.edits[0].exact.count(0));
        // vertex 0 now 106 bits: a low part in the file
        const auto& x0 = h.edits[0].exact.at(0);
        CHECK((x0[0] - R(0.25)).get_sign() > 0);
        CHECK(same(h.edits[0].exact.at(4), {{t3, t3, t3 + R(0x1p-120)}}));
        const auto g = history::VolumeHistory::from_bytes(h.to_bytes());
        CHECK(same(g.edits[0].exact.at(0), x0));
        CHECK(same(g.edits[0].exact.at(4), h.edits[0].exact.at(4)));
    }
}

TEST_CASE("volume-history-bytes", "[volume_map]")
{
    // A volume history in memory is the bytes of its file, as a surface history is: what the
    // memory route returns, and what read_history and write_history take along with the others.
    using Catch::Matchers::ContainsSubstring;
    history::VolumeHistory h;
    h.regions = {{}, {1}};
    h.tag_names = {{1, "inside"}};
    h.surface = history::SurfaceKey{3, 77};
    history::VolumeEdit e;
    e.op = history::VolumeOp::smooth;
    e.first_edit = 1;
    e.n_edits = 2;
    e.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    e.surface_before = {0, history::kNoVertex, 1, 2};
    e.surface_after = e.surface_before;
    e.moved = {{0, Eigen::Vector3d(0.1, 0.1, 0.1)}};
    e.tets = {{{0, 1, 2, 3}}};
    e.regions = {1};
    e.op_vertices = {0};
    h.edits.push_back(e);

    const std::vector<uint8_t> bytes = h.to_bytes();
    CHECK(std::string(bytes.begin(), bytes.begin() + 8) == "WMTKVOLH");
    CHECK(history::is_volume_history(bytes));
    const auto g = history::VolumeHistory::from_bytes(bytes);
    CHECK(g.regions == h.regions);
    CHECK(g.tag_names == h.tag_names);
    CHECK(g.surface == h.surface);
    REQUIRE(g.edits.size() == 1);
    CHECK(g.edits[0].moved == e.moved);
    CHECK(g.to_bytes() == bytes);

    // The file is the bytes, whichever way it is written.
    const std::string path =
        (std::filesystem::temp_directory_path() /
         ("wmtk_volume_bytes_" + std::to_string(std::random_device{}()) + ".wmtkvol"))
            .string();
    h.save(path);
    CHECK(history::read_history(path) == bytes);
    std::filesystem::remove(path);
    history::write_history(path, bytes);
    CHECK(history::VolumeHistory::load(path).to_bytes() == bytes);
    std::filesystem::remove(path);

    // Each kind where the other is wanted is refused, by name.
    history::SurfaceHistory s;
    s.vertices = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(0, 1, 0)};
    s.vertex_alive.assign(3, 1);
    s.faces = {{{0, 1, 2}}};
    s.face_alive.assign(1, 1);
    CHECK_FALSE(history::is_volume_history(s.to_bytes()));
    CHECK_THROWS_WITH(history::face_size(bytes), ContainsSubstring("is a volume history"));
    CHECK_THROWS_WITH(
        history::SurfaceHistory::from_bytes(bytes),
        ContainsSubstring("is a volume history"));
    CHECK_THROWS_WITH(
        history::VolumeHistory::from_bytes(s.to_bytes()),
        ContainsSubstring("is not a volume history"));
    // Another version, or bytes cut short, are refused before anything is written.
    std::vector<uint8_t> other = bytes;
    other[8] = 9;
    CHECK_THROWS_WITH(history::is_volume_history(other), ContainsSubstring("version 9"));
    CHECK_THROWS_WITH(history::write_history(path, other), ContainsSubstring("version 9"));
    CHECK_THROWS_WITH(
        history::write_history(path, std::vector<uint8_t>(bytes.begin(), bytes.begin() + 10)),
        ContainsSubstring("truncated"));
    CHECK(!std::filesystem::exists(path));
    CHECK_THROWS_WITH(
        history::VolumeHistory::from_bytes(std::vector<uint8_t>(bytes.begin(), bytes.end() - 3)),
        ContainsSubstring("the volume history given"));
}

namespace {

std::string temp_path(const std::string& name)
{
    return (std::filesystem::temp_directory_path() /
            ("wmtk_" + name + "_" + std::to_string(std::random_device{}()) + ".vol"))
        .string();
}

/// A volume history file written byte by byte (VolumeHistory.cpp has the layout), to damage.
struct RawVolumeFile
{
    std::vector<uint8_t> bytes;
    void u8(const uint8_t b) { bytes.push_back(b); }
    void varint(uint64_t n)
    {
        do {
            uint8_t b = n & 0x7F;
            n >>= 7;
            if (n) b |= 0x80;
            bytes.push_back(b);
        } while (n);
    }
    void f64(const double x)
    {
        uint8_t b[8];
        std::memcpy(b, &x, 8);
        bytes.insert(bytes.end(), b, b + 8);
    }
    /// The header: no offset, no surface key, the regions {} and {1}, no names, n_edits edits.
    void header(const uint64_t n_edits)
    {
        for (const char c : std::string("WMTKVOLH")) u8(uint8_t(c));
        const uint32_t version = 2;
        uint8_t v[4];
        std::memcpy(v, &version, 4);
        bytes.insert(bytes.end(), v, v + 4);
        varint(0); // surface_edit_offset
        u8(0); // no surface key
        varint(2); // regions
        varint(0);
        varint(1);
        varint(2); // the tag 1, zigzagged
        varint(0); // tag names
        varint(n_edits);
    }
    /// The vertices of an edit: ids from `first` up, each with its position, on no surface.
    void vertices(const std::vector<Eigen::Vector3d>& P, const uint64_t first = 0)
    {
        varint(P.size());
        for (size_t v = 0; v < P.size(); ++v) {
            varint(v == 0 ? 2 * first : 2); // zigzag of the difference from the previous id
            u8(1);
            for (int k = 0; k < 3; ++k) f64(P[v][k]);
        }
    }
    void tet(const std::array<uint32_t, 4>& t, const uint32_t region)
    {
        for (const uint32_t v : t) varint(v);
        varint(region);
    }
    std::string save(const std::string& name) const
    {
        const std::string path = temp_path(name);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        return path;
    }
};

const std::vector<Eigen::Vector3d> kFive = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}};

/// A 2-3 swap of the five points: (0,1,2,3) and (1,2,3,4) become three tets around (0, 4).
RawVolumeFile swap_file()
{
    RawVolumeFile f;
    f.header(1);
    f.u8(uint8_t(history::VolumeOp::swap_23));
    f.varint(3); // first_edit
    f.varint(1); // n_edits
    f.vertices(kFive);
    f.varint(0); // moved
    f.varint(2);
    f.tet({{0, 1, 2, 3}}, 0);
    f.tet({{1, 2, 3, 4}}, 1);
    f.varint(0); // op vertices
    f.u8(0); // not derived
    f.varint(2); // removed
    f.varint(0);
    f.varint(1);
    f.varint(3); // added
    f.tet({{0, 1, 2, 4}}, 0);
    f.tet({{0, 2, 3, 4}}, 0);
    f.tet({{0, 3, 1, 4}}, 1);
    return f;
}

/// Loads a damaged file: it must throw, not crash.
void check_corrupt(const RawVolumeFile& f, const std::string& name)
{
    const std::string path = f.save(name);
    CHECK_THROWS_AS(history::VolumeHistory::load(path), std::runtime_error);
    std::filesystem::remove(path);
}

} // namespace

TEST_CASE("volume-history-damaged", "[volume_map]")
{
    {
        // the file the damaged ones are made from loads
        const std::string path = swap_file().save("swap");
        const auto h = history::VolumeHistory::load(path);
        std::filesystem::remove(path);
        REQUIRE(h.edits.size() == 1);
        CHECK(h.edits[0].removed == std::vector<uint32_t>{0, 1});
        CHECK(h.edits[0].added.size() == 3);
    }
    SECTION("a swap that removes no tet")
    {
        RawVolumeFile f;
        f.header(1);
        f.u8(uint8_t(history::VolumeOp::swap_32));
        f.varint(3);
        f.varint(1);
        f.vertices(kFive);
        f.varint(0);
        f.varint(1);
        f.tet({{0, 1, 2, 3}}, 0);
        f.varint(0);
        f.u8(0);
        f.varint(0); // removed: none
        f.varint(1);
        f.tet({{1, 2, 3, 4}}, 0);
        check_corrupt(f, "swap_none");
    }
    SECTION("a collapse of a vertex into itself")
    {
        RawVolumeFile f;
        f.header(1);
        f.u8(uint8_t(history::VolumeOp::collapse));
        f.varint(3);
        f.varint(1);
        f.vertices(kFive);
        f.varint(0);
        f.varint(2);
        f.tet({{0, 1, 2, 3}}, 0);
        f.tet({{1, 2, 3, 4}}, 0);
        f.varint(2); // op vertices: 1, 1
        f.varint(1);
        f.varint(1);
        f.u8(1); // derived
        check_corrupt(f, "collapse_same");
    }
    SECTION("a tet with a repeated vertex")
    {
        RawVolumeFile f;
        f.header(1);
        f.u8(uint8_t(history::VolumeOp::smooth));
        f.varint(3);
        f.varint(1);
        f.vertices(kFive);
        f.varint(0);
        f.varint(1);
        f.tet({{0, 1, 1, 3}}, 0);
        f.varint(1);
        f.varint(0);
        f.u8(0);
        f.varint(0);
        f.varint(0);
        check_corrupt(f, "repeated");
    }
    SECTION("a vertex id far past those read so far")
    {
        // 2^30 in a file of a few hundred bytes: refused before anything is sized by it
        RawVolumeFile f;
        f.header(1);
        f.u8(uint8_t(history::VolumeOp::smooth));
        f.varint(3);
        f.varint(1);
        f.vertices(kFive, uint64_t(1) << 30);
        f.varint(0);
        f.varint(1);
        f.tet({{0, 1, 2, 3}}, 0);
        f.varint(1);
        f.varint(0);
        f.u8(0);
        f.varint(0);
        f.varint(0);
        check_corrupt(f, "big_id");
    }
    SECTION("a position that is not a number")
    {
        std::vector<Eigen::Vector3d> P = kFive;
        P[2][1] = std::numeric_limits<double>::quiet_NaN();
        RawVolumeFile f;
        f.header(1);
        f.u8(uint8_t(history::VolumeOp::smooth));
        f.varint(3);
        f.varint(1);
        f.vertices(P);
        f.varint(0);
        f.varint(1);
        f.tet({{0, 1, 2, 3}}, 0);
        f.varint(1);
        f.varint(0);
        f.u8(0);
        f.varint(0);
        f.varint(0);
        check_corrupt(f, "nan");
    }
    SECTION("two operations that made the same surface edit")
    {
        RawVolumeFile one = swap_file();
        RawVolumeFile f;
        f.header(2);
        const size_t header = f.bytes.size();
        const std::vector<uint8_t> edit(one.bytes.begin() + header, one.bytes.end());
        f.bytes.insert(f.bytes.end(), edit.begin(), edit.end());
        // the second's vertices are the first's: ids 0..4 again
        f.bytes.insert(f.bytes.end(), edit.begin(), edit.end());
        check_corrupt(f, "same_edit");
    }
    SECTION("every truncation and every bit flipped")
    {
        // Each one loads or throws; none crashes or runs out of memory.
        const RawVolumeFile f = swap_file();
        size_t loaded = 0;
        for (size_t n = 0; n < f.bytes.size(); ++n) {
            RawVolumeFile g;
            g.bytes.assign(f.bytes.begin(), f.bytes.begin() + n);
            const std::string path = g.save("truncated");
            CHECK_THROWS(history::VolumeHistory::load(path));
            std::filesystem::remove(path);
        }
        for (size_t n = 12; n < f.bytes.size(); ++n) {
            for (int bit = 0; bit < 8; ++bit) {
                RawVolumeFile g = f;
                g.bytes[n] ^= uint8_t(1 << bit);
                const std::string path = g.save("flipped");
                try {
                    history::VolumeHistory::load(path);
                    ++loaded;
                } catch (const std::runtime_error&) {
                }
                std::filesystem::remove(path);
            }
        }
        CHECK(loaded > 0); // flips in positions, say
    }
}

TEST_CASE("volume-history-save-checks", "[volume_map]")
{
    // An edit put together by hand is checked as a file's is, and saved with its ids renumbered
    // densely: ids of its own far apart load as 0, 1, ...
    history::VolumeHistory h;
    h.regions = {{}};
    history::VolumeEdit e;
    e.op = history::VolumeOp::smooth;
    e.first_edit = 0;
    e.n_edits = 1;
    e.positions = {kFive[0], kFive[1], kFive[2], kFive[3]};
    e.vertices = {1000, 7, uint64_t(1) << 40, 3};
    e.surface_before = e.surface_after = {0, 1, 2, history::kNoVertex};
    e.moved = {{0, Eigen::Vector3d(0.1, 0.1, 0.1)}};
    e.tets = {{{0, 1, 2, 3}}};
    e.regions = {0};
    e.op_vertices = {0};
    h.edits.push_back(e);
    const std::string path = temp_path("save_checks");
    h.save(path);
    const auto g = history::VolumeHistory::load(path);
    REQUIRE(g.edits.size() == 1);
    CHECK(g.edits[0].vertices == std::vector<uint64_t>{0, 1, 2, 3});
    CHECK(g.edits[0].positions_after()[0] == Eigen::Vector3d(0.1, 0.1, 0.1));

    h.edits[0].surface_after.pop_back();
    CHECK_THROWS_AS(h.save(path), std::runtime_error);
    h.edits[0] = e;
    h.edits[0].regions = {1};
    CHECK_THROWS_AS(h.save(path), std::runtime_error);
    h.edits[0] = e;
    h.edits[0].op_vertices = {};
    CHECK_THROWS_AS(h.save(path), std::runtime_error);
    std::filesystem::remove(path);
}

namespace {

/// Where square_history() moves corner 1 to.
const Eigen::Vector3d kMovedCorner(0.9, 0.2, 0);

/// A square of two triangles in the plane z = 0, its corners moved one by one in four edits:
/// corner 1 to kMovedCorner, the others where they are.
history::SurfaceHistory square_history()
{
    history::SurfaceHistory h;
    h.vertices = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
    h.vertex_alive.assign(4, 1);
    h.faces = {{{0, 1, 2}}, {{0, 2, 3}}};
    h.face_alive.assign(2, 1);
    for (uint64_t v = 0; v < 4; ++v) {
        history::Edit e{history::EditKind::move_vertices, {}, {}, {}};
        e.moves.push_back({v, v == 1 ? kMovedCorner : h.vertices[v]});
        h.edits.push_back(e);
    }
    return h;
}

/// The move of square_history()'s edit 1 as a volume history saw it: the tets on either side of
/// the square, a cone over it from (0.5, 0.5, +-1).
history::VolumeHistory square_volume(const history::SurfaceHistory& h)
{
    history::VolumeHistory v;
    v.regions = {{0}, {1}};
    v.surface = history::surface_key(h);
    history::VolumeEdit e;
    e.op = history::VolumeOp::smooth;
    e.first_edit = 1;
    e.n_edits = 1;
    e.positions =
        {h.vertices[0], h.vertices[1], h.vertices[2], h.vertices[3], {0.5, 0.5, 1}, {0.5, 0.5, -1}};
    e.surface_before = {0, 1, 2, 3, history::kNoVertex, history::kNoVertex};
    e.surface_after = e.surface_before;
    e.moved = {{1, kMovedCorner}};
    e.tets = {{{0, 1, 2, 4}}, {{0, 2, 3, 4}}, {{0, 2, 1, 5}}, {{0, 3, 2, 5}}};
    e.regions = {1, 1, 0, 0};
    e.op_vertices = {1};
    v.edits.push_back(e);
    return v;
}

} // namespace

TEST_CASE("volume-dd-cone-boundaries", "[volume_map]")
{
    // A point the double-double bounds put on a boundary between cones from the centre (or on a
    // face between tets): every cone (tet) that may hold it, each by its own formula, those
    // formulas' exact values within their bounds; and a box straddling the boundary, its terms
    // in x carried through: at each x, the exact exit within the bounds of its face's exit there.
    using namespace volume;
    const Positions P =
        {{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    Tets T;
    for (const Vid a : {Vid(1), Vid(2)}) {
        for (const Vid b : {Vid(3), Vid(4)}) {
            for (const Vid c : {Vid(5), Vid(6)}) {
                const bool flip = (a == 2) != (b == 4) != (c == 6);
                T.push_back(flip ? Tet{{0, a, c, b}} : Tet{{0, a, b, c}});
            }
        }
    }
    auto S = StarPatch::make(T, P);
    REQUIRE(S);
    const Eigen::Vector3d s(1. / 16, 1. / 32, 1. / 64);
    REQUIRE(S->set_centre(s));
    using Rat = wmtk::Rational;
    const auto point = [](const Eigen::Vector3d& x) {
        return bounded::Point{
            {bounded::Bounded(x[0]), bounded::Bounded(x[1]), bounded::Bounded(x[2])}};
    };
    const auto value_at = [](const bounded::Bounded& b, const std::array<Rat, 3>& x) {
        Rat c = bounded::exact(b.v);
        for (int k = 0; k < 3; ++k) c = c + Rat(b.g[size_t(k)]) * x[size_t(k)];
        return c;
    };
    const auto within = [](const Rat& exact, const Rat& c, const double e) {
        const Rat d = exact - c;
        return d <= Rat(e) && Rat(0.) - d <= Rat(e);
    };
    // the exact exit of x (from the box's point at xs) within the bounds of the same face's exit
    const auto exits_hold = [&](const std::vector<StarPatch::DDExit>& exits,
                                const QPoint& x,
                                const std::array<Rat, 3>& xs) {
        const StarPatch::ExactExit ex = S->exit(x);
        for (const auto& d : exits) {
            if (d.face != ex.face) continue;
            bool ok = within(ex.t, value_at(d.t, xs), d.t.e);
            for (int k = 0; k < 3; ++k) {
                ok = ok && within(ex.w[size_t(k)], value_at(d.w[size_t(k)], xs), d.w[size_t(k)].e);
            }
            return ok;
        }
        return false;
    };
    const std::array<Rat, 3> origin = {{Rat(0.), Rat(0.), Rat(0.)}};

    // strictly inside the cone over (+x, +y, +z): that one, strict
    {
        const Eigen::Vector3d x(0.3, 0.25, 0.2);
        const auto exits = S->exit_dd(point(x));
        REQUIRE(exits.size() == 1);
        CHECK(exits[0].strict);
        CHECK(S->exit_dd(point(x), true).size() == 1);
        CHECK(exits_hold(exits, to_q(x), origin));
    }
    // on the plane through the centre, +y and +z: between the cones over (+x, +y, +z) and
    // (-x, +y, +z), both, neither strict; none strictly
    const Eigen::Vector3d on = 0.5 * s + 0.25 * P[3] + 0.25 * P[5]; // exactly
    {
        const auto exits = S->exit_dd(point(on));
        REQUIRE(exits.size() == 2);
        CHECK_FALSE(exits[0].strict);
        CHECK_FALSE(exits[1].strict);
        CHECK(S->exit_dd(point(on), true).empty());
        CHECK(exits_hold(exits, to_q(on), origin));
    }
    // a box across that plane: x[0] = on[0] + 2^-30 x0, x0 in [-1, 1]
    {
        bounded::Point X = point(on);
        X[0].g = {{std::ldexp(1., -30), 0, 0}};
        const auto exits = S->exit_dd(X);
        REQUIRE(exits.size() == 2);
        for (const double x0 : {-1., -0.5, 0., 0.25, 1.}) {
            CAPTURE(x0);
            QPoint q = to_q(on);
            q[0] = q[0] + Rat(std::ldexp(x0, -30));
            CHECK(exits_hold(exits, q, {{Rat(x0), Rat(0.), Rat(0.)}}));
        }
    }
    // tets: on the face (0, +y, +z) between two, both; inside one, it; out of the patch, none
    const auto located_hold =
        [&](const std::vector<std::pair<size_t, std::array<bounded::Bounded, 4>>>& L,
            const Eigen::Vector3d& y) {
            for (const auto& [k, l] : L) {
                bounded::Point c = S->dd_exact(T[k][0]);
                for (int d = 0; d < 3; ++d) c[size_t(d)] = l[0] * c[size_t(d)];
                for (int m = 1; m < 4; ++m) {
                    const bounded::Point cm = S->dd_exact(T[k][size_t(m)]);
                    for (int d = 0; d < 3; ++d)
                        c[size_t(d)] = c[size_t(d)] + l[size_t(m)] * cm[size_t(d)];
                }
                for (int d = 0; d < 3; ++d) {
                    if (!(c[size_t(d)].lower() <= y[d] && y[d] <= c[size_t(d)].upper()))
                        return false;
                }
            }
            return true;
        };
    {
        const Eigen::Vector3d y(0, 0.25, 0.25);
        CHECK_FALSE(S->locate_dd(point(y)));
        const auto L = S->locate_dd_all(point(y));
        CHECK(L.size() == 2);
        CHECK(located_hold(L, y));
    }
    {
        const Eigen::Vector3d y(0.1, 0.2, 0.3);
        const auto one = S->locate_dd(point(y));
        REQUIRE(one);
        const auto L = S->locate_dd_all(point(y));
        REQUIRE(L.size() == 1);
        CHECK(L[0].first == one->first);
        CHECK(located_hold(L, y));
    }
    CHECK(S->locate_dd_all(point(Eigen::Vector3d(2, 2, 2))).empty());
}

TEST_CASE("volume-map-pairing", "[volume_map]")
{
    const history::SurfaceHistory h = square_history();
    {
        const VolumeMap map(h, square_volume(h));
        CHECK(map.history().edits.size() == 1);
    }
    // saved and loaded, the key is the same
    {
        const std::string path = temp_path("pairing");
        h.save(path);
        const auto g = history::SurfaceHistory::load(path);
        std::filesystem::remove(path);
        CHECK(history::surface_key(g) == history::surface_key(h));
    }
    // a surface history with another edit, or one more
    history::SurfaceHistory other = h;
    other.edits[2].moves[0].pos[2] = 1e-3;
    CHECK(history::surface_key(other) != history::surface_key(h));
    CHECK_THROWS_AS(VolumeMap(other, square_volume(h)), std::runtime_error);
    other = h;
    other.edits.push_back(other.edits.back());
    CHECK_THROWS_AS(VolumeMap(other, square_volume(h)), std::runtime_error);
    // without a key, what the pair can be checked by alone: the surface edits it names are
    // there, and so are the surface vertices
    history::VolumeHistory v = square_volume(h);
    v.surface.reset();
    v.edits[0].first_edit = 4;
    CHECK_THROWS_AS(VolumeMap(h, v), std::runtime_error);
    v = square_volume(h);
    v.surface.reset();
    v.surface_edit_offset = 3;
    CHECK_THROWS_AS(VolumeMap(h, v), std::runtime_error);
    v = square_volume(h);
    v.surface.reset();
    v.edits[0].surface_before[4] = 9;
    CHECK_THROWS_AS(VolumeMap(h, v), std::runtime_error);
    // and the key goes through a file
    v = square_volume(h);
    const std::string path = temp_path("pairing_volume");
    v.save(path);
    const auto w = history::VolumeHistory::load(path);
    std::filesystem::remove(path);
    REQUIRE(w.surface);
    CHECK(*w.surface == history::surface_key(h));
}

namespace {

/// square_volume()'s tets, in the positions before its edit or after, as a mesh file holds them.
MeshData square_mesh(const history::VolumeHistory& v, const bool after)
{
    const history::VolumeEdit& e = v.edits[0];
    const auto P = after ? e.positions_after() : e.positions;
    MeshData m;
    m.V.resize(Eigen::Index(P.size()), 3);
    for (size_t i = 0; i < P.size(); ++i) m.V.row(Eigen::Index(i)) = P[i].transpose();
    auto& T = m.cells[CellType::Tetrahedron].connectivity;
    T.resize(Eigen::Index(e.tets.size()), 4);
    for (size_t t = 0; t < e.tets.size(); ++t) {
        for (int k = 0; k < 4; ++k) T(Eigen::Index(t), k) = e.tets[t][k];
    }
    return m;
}

/// The files of square_history() and square_volume(), and the meshes before and after.
struct SquareFiles
{
    std::string surface = temp_path("square_surface"), volume = temp_path("square_volume");
    std::string in = temp_path("square_in") + ".msh", out = temp_path("square_out") + ".msh";
    SquareFiles()
    {
        const history::SurfaceHistory h = square_history();
        const history::VolumeHistory v = square_volume(h);
        h.save(surface);
        v.save(volume);
        io::write_mesh(in, square_mesh(v, false));
        io::write_mesh(out, square_mesh(v, true));
    }
    ~SquareFiles()
    {
        for (const auto& p : {surface, volume, in, out}) std::filesystem::remove(p);
    }
    VolumeTracking load() const { return VolumeTracking::load(surface, volume, in, out); }
};

/// Points in each of square_volume()'s tets, one of a tet it does not have, one not a number.
std::vector<TetPoint> square_points()
{
    std::vector<TetPoint> pts;
    for (uint64_t t = 0; t < 4; ++t) {
        for (const Eigen::Vector4d& b :
             {Eigen::Vector4d(0.25, 0.25, 0.25, 0.25), Eigen::Vector4d(0.1, 0.6, 0.2, 0.1)}) {
            pts.push_back({t, b});
        }
    }
    pts.push_back({17, Eigen::Vector4d::Constant(0.25)});
    pts.push_back({0, Eigen::Vector4d(std::numeric_limits<double>::quiet_NaN(), 0, 0, 1)});
    return pts;
}

bool same_points(const std::vector<TetPoint>& a, const std::vector<TetPoint>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].tet != b[i].tet) return false;
        if (a[i].tet != kNoId && (a[i].bary - b[i].bary).norm() > 1e-12) return false;
    }
    return true;
}

} // namespace

TEST_CASE("volume-tracking-moved", "[volume_map]")
{
    // A VolumeTracking moved, copied, or kept in a vector that grows maps as the one loaded:
    // its locators share the meshes, which a move does not leave behind.
    const SquareFiles files;
    VolumeTracking a = files.load();
    const std::vector<TetPoint> pts = square_points();
    const auto there = a.to_output(pts);
    const auto back = a.to_input(there);
    REQUIRE(there.size() == pts.size());
    for (size_t i = 0; i + 2 < pts.size(); ++i) {
        REQUIRE(there[i].tet != kNoId);
        CHECK(back[i].tet != kNoId);
    }
    CHECK(there[pts.size() - 2].tet == kNoId);
    CHECK(there[pts.size() - 1].tet == kNoId);
    const auto maps_as_loaded = [&](const VolumeTracking& t) {
        CHECK(same_points(t.to_output(pts), there));
        CHECK(same_points(t.to_input(there), back));
    };
    VolumeTracking b = std::move(a);
    maps_as_loaded(b);
    VolumeTracking c = b;
    maps_as_loaded(c);
    maps_as_loaded(b);
    std::vector<VolumeTracking> v;
    for (int k = 0; k < 9; ++k) v.push_back(k % 3 == 0 ? files.load() : c);
    v.push_back(std::move(b));
    for (const VolumeTracking& t : v) maps_as_loaded(t);
    a = std::move(v.back());
    v.clear();
    maps_as_loaded(a);
    maps_as_loaded(c);
}

TEST_CASE("volume-tracking-in-memory", "[volume_map]")
{
    // The histories and the meshes as objects map as the files they are saved to.
    const SquareFiles files;
    const VolumeTracking loaded = files.load();
    const history::SurfaceHistory h = square_history();
    const history::VolumeHistory v = square_volume(h);
    const VolumeTracking tracking(h, v, square_mesh(v, false), square_mesh(v, true));
    REQUIRE(tracking.has_meshes());
    CHECK(tracking.input_mesh().tets == loaded.input_mesh().tets);
    const std::vector<TetPoint> pts = square_points();
    const auto there = loaded.to_output(pts);
    CHECK(same_points(tracking.to_output(pts), there));
    CHECK(same_points(tracking.to_input(there), loaded.to_input(there)));

    // Positions, with or without the meshes: as the map gives them, regions and all, and back.
    std::vector<Eigen::Vector3d> xyz;
    std::vector<VolumePoint> want;
    for (const TetPoint& p : pts) {
        if (p.tet >= v.edits[0].tets.size() || !p.bary.allFinite()) continue;
        VolumePoint q;
        q.position.setZero();
        for (int k = 0; k < 4; ++k) {
            q.position += p.bary[k] * v.edits[0].positions[v.edits[0].tets[p.tet][k]];
        }
        xyz.push_back(q.position);
        want.push_back(q);
    }
    xyz.push_back(Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()));
    want.push_back({});
    want = tracking.map().to_output(want);
    const VolumeTracking positions_only(h, v);
    CHECK_FALSE(positions_only.has_meshes());
    CHECK_THROWS_AS(positions_only.to_output(pts), std::runtime_error);
    CHECK_THROWS_AS(positions_only.input_mesh(), std::runtime_error);
    for (const VolumeTracking* t : {&tracking, &positions_only}) {
        const auto out = t->map_positions(xyz, true);
        REQUIRE(out.size() == xyz.size());
        std::vector<Eigen::Vector3d> there_xyz;
        std::vector<uint32_t> regions;
        for (size_t i = 0; i + 1 < out.size(); ++i) {
            CHECK(out[i].position == want[i].position);
            CHECK(out[i].region == want[i].region);
            CHECK(out[i].region != VolumePoint::kAnyRegion);
            there_xyz.push_back(out[i].position);
            regions.push_back(out[i].region);
        }
        CHECK(std::isnan(out.back().position[0]));
        const auto back = t->map_positions(there_xyz, false, regions);
        for (size_t i = 0; i < back.size(); ++i) {
            CHECK((back[i].position - xyz[i]).norm() < 1e-12);
            CHECK(back[i].region == regions[i]);
        }
        CHECK_THROWS_AS(t->map_positions(xyz, true, {0}), std::runtime_error);
    }

    // A mesh without tets is refused.
    MeshData no_tets = square_mesh(v, false);
    no_tets.cells.clear();
    CHECK_THROWS_AS(VolumeTracking(h, v, no_tets, square_mesh(v, true)), std::runtime_error);
}

TEST_CASE("volume-map-app", "[volume_map]")
{
    // The tracking app's map_volume, on tet points and on positions, writes what VolumeTracking
    // gives; volume reports on the map.
    const SquareFiles files;
    const VolumeTracking loaded = files.load();
    std::vector<TetPoint> pts = square_points();
    pts.pop_back(); // not a number, which a file of points has no way to say
    const std::string points = temp_path("points") + ".txt", out = temp_path("mapped") + ".txt";
    {
        std::ofstream f(points);
        f.precision(17);
        for (const TetPoint& p : pts) {
            f << (p.tet == 17 ? -1 : int64_t(p.tet));
            for (int k = 0; k < 4; ++k) f << " " << p.bary[k];
            f << "\n";
        }
    }
    const nlohmann::json base = {
        {"application", "tracking"},
        {"history", files.surface},
        {"volume_history", files.volume},
        {"tet_mesh", files.in},
        {"output_tet_mesh", files.out},
        {"points", points},
        {"output_points", out}};
    nlohmann::json j = base;
    j["operation"] = "map_volume";
    components::tracking::tracking(j);
    const auto there = loaded.to_output(pts);
    {
        std::ifstream f(out);
        for (size_t i = 0; i < pts.size(); ++i) {
            int64_t t;
            Eigen::Vector4d b;
            REQUIRE(f >> t);
            for (int k = 0; k < 4; ++k) f >> b[k];
            if (there[i].tet == kNoId) {
                CHECK(t == -1);
                continue;
            }
            CHECK(uint64_t(t) == there[i].tet);
            CHECK((b - there[i].bary).norm() < 1e-12);
        }
    }
    {
        std::ofstream f(points);
        f << "0.5 0.4 0.3\n0.5 0.4 -0.3 # a comment\n";
    }
    j["direction"] = "to_input";
    components::tracking::tracking(j);
    {
        std::ifstream f(out);
        Eigen::Vector3d x;
        REQUIRE(f >> x[0] >> x[1] >> x[2]);
        CHECK(x.allFinite());
    }
    // Subnormal numbers are accepted in map_volume input, while overflow and malformed tokens fail.
    {
        std::ofstream f(points);
        f.precision(17);
        f << "0.5 0.4 0.3 " << 1.344784091278878e-308 << " 0 0\n";
    }
    CHECK_NOTHROW(components::tracking::tracking(j));
    {
        std::ofstream f(points);
        f << "0.5 1e400 0.3\n";
    }
    CHECK_THROWS_AS(components::tracking::tracking(j), std::runtime_error);
    {
        std::ofstream f(points);
        f << "0.5 0.4abc 0.3\n";
    }
    CHECK_THROWS_AS(components::tracking::tracking(j), std::runtime_error);
    j = base;
    j["operation"] = "volume";
    j["samples"] = 50;
    CHECK_NOTHROW(components::tracking::tracking(j));
    for (const auto& p : {points, out}) std::filesystem::remove(p);
}

TEST_CASE("volume-map-app-memory", "[volume_map]")
{
    // volume on the memory route: the bytes of both histories and the meshes of the call, where
    // the file route reads files; its report says what the log does, on both routes.
    using Catch::Matchers::ContainsSubstring;
    const history::SurfaceHistory h = square_history();
    const history::VolumeHistory v = square_volume(h);
    const MeshMap meshes{{"start", square_mesh(v, false)}, {"end", square_mesh(v, true)}};
    const nlohmann::json base = {
        {"history", nlohmann::json::binary(h.to_bytes())},
        {"volume_history", nlohmann::json::binary(v.to_bytes())},
        {"operation", "volume"},
        {"samples", 50}};
    nlohmann::json j = base;
    j["tet_mesh"] = "start";
    j["output_tet_mesh"] = "end";
    const auto [outputs, report] = components::tracking::tracking(j, meshes);
    CHECK(outputs.empty());
    CHECK(report.at("operations") == 1);
    CHECK(report.at("samples") == 50);
    CHECK(report.at("stats").at("built") == 1);
    CHECK(report.at("stats").at("failed") == 0);
    CHECK(report.at("moved").get<size_t>() > 0);
    CHECK(report.at("det_j").at("nonpositive") == 0);
    CHECK(report.at("located") == 50);
    CHECK(report.at("regions_kept") == 50);
    CHECK(report.at("round_trip").at("max").get<double>() < 1e-12);
    // certify and source_accuracy reach the map: finer than doubles hold, certify stores every
    // point it maps with a further term; off, none.
    const auto tailed = [&]() {
        return components::tracking::tracking(j, meshes).second.at("stats").at("tailed");
    };
    j["source_accuracy"] = std::ldexp(1.0, -60);
    CHECK(tailed().get<size_t>() > 0);
    j["certify"] = false;
    CHECK(tailed() == 0);
    // Without the meshes, every operation's map is built.
    const nlohmann::json built = components::tracking::tracking(base, {}).second;
    CHECK(built.at("stats").at("built") == 1);
    CHECK_FALSE(built.contains("samples"));

    // The memory route takes the bytes, not a file name, and meshes it is given; the file route
    // takes files.
    j["volume_history"] = "square.wmtkvol";
    CHECK_THROWS_WITH(
        components::tracking::tracking(j, meshes),
        ContainsSubstring("not a file name"));
    j = base;
    j["tet_mesh"] = "elsewhere";
    CHECK_THROWS_WITH(
        components::tracking::tracking(j, meshes),
        ContainsSubstring("Unknown input mesh"));
    const SquareFiles files;
    CHECK_THROWS_WITH(
        components::tracking::tracking(
            {{"application", "tracking"},
             {"history", files.surface},
             {"volume_history", base.at("volume_history")},
             {"operation", "volume"}}),
        ContainsSubstring("volume_history is a file on the file route"));
}

TEST_CASE("volume-region-labels", "[volume_map]")
{
    // A tet's groups are the labels io::collect_tags gives the tags: two named alike become
    // "a" and "a_", and the untagged tets are "ambient" -- unless a tag is, and then in none.
    const history::SurfaceHistory h = square_history();
    history::VolumeHistory v = square_volume(h);
    v.regions = {{}, {0}, {1}, {2}};
    v.tag_names = {{0, "a"}, {1, "a_"}, {2, "tag_2"}};
    {
        const VolumeMap map(h, v);
        CHECK(map.region_of_groups({"a"}) == 1u);
        CHECK(map.region_of_groups({"a_"}) == 2u);
        CHECK(map.region_of_groups({"ambient"}) == 0u);
        CHECK(map.region_of_groups({}) == 0u);
        CHECK_FALSE(map.region_of_groups({"b"}));
    }
    v.tag_names = {{0, "ambient"}, {1, "ambient_"}};
    {
        const VolumeMap map(h, v);
        CHECK(map.region_of_groups({"ambient"}) == 1u);
        CHECK(map.region_of_groups({"ambient_"}) == 2u);
        CHECK(map.region_of_groups({}) == 0u);
    }

    // The tets above the square tagged with the tag labelled "ambient" (an application that keeps
    // the background as a tag of its own, the offset's tag 0), those below with a body b: a point
    // above keeps its region, follows the corner that moves, and lands in a tet of the tag. (Until
    // 2026-11 the tets below carried no tag, which a mesh labelling its background may not.)
    v = square_volume(h);
    v.regions = {{1}, {0}};
    v.tag_names = {{0, "ambient"}, {1, "b"}};
    std::array<MeshData, 2> meshes = {square_mesh(v, false), square_mesh(v, true)};
    for (MeshData& m : meshes) {
        DataMatrix<uint8_t> tags = DataMatrix<uint8_t>::Zero(4, 2);
        for (int t = 0; t < 4; ++t) {
            tags(t, 0) = v.edits[0].regions[size_t(t)] == 1;
            tags(t, 1) = v.edits[0].regions[size_t(t)] == 0;
        }
        m.cells[CellType::Tetrahedron].attributes["tags"] = {tags, {"ambient", "b"}};
    }
    const VolumeTracking tracking(h, v, meshes[0], meshes[1]);
    const TetPoint p{0, Eigen::Vector4d(0.1, 0.6, 0.2, 0.1)}; // near corner 1, above
    const auto there = tracking.to_output({p});
    REQUIRE(there[0].tet != kNoId);
    const auto& out = tracking.output_mesh();
    CHECK(out.group_sets[out.groups[there[0].tet]] == std::set<std::string>{"ambient"});
    const auto position = [](const TetMeshData& m, const TetPoint& q) {
        Eigen::Vector3d x = Eigen::Vector3d::Zero();
        for (int k = 0; k < 4; ++k) x += q.bary[k] * m.vertices[m.tets[q.tet][k]];
        return x;
    };
    CHECK((position(out, there[0]) - position(tracking.input_mesh(), p)).norm() > 1e-3);
    CHECK(tracking.map().stats().region_changed == 0);
}

TEST_CASE("volume-map-threads", "[volume_map]")
{
    // One map, queried from several threads at once: each gets what one thread alone gets, and
    // the stats count every point once. The second operation is a collapse whose tets do not
    // fit it, so every point goes through a map that fails, which the stats count.
    const history::SurfaceHistory h = square_history();
    history::VolumeHistory v = square_volume(h);
    history::VolumeEdit bad = v.edits[0];
    bad.op = history::VolumeOp::collapse;
    bad.first_edit = 2;
    bad.positions = bad.positions_after();
    bad.moved.clear();
    bad.op_vertices = {0, 1};
    bad.removed = {0};
    v.edits.push_back(bad);
    const VolumeMap map(h, v);
    std::vector<VolumePoint> pts;
    std::mt19937 rng(3);
    for (int i = 0; i < 1000; ++i) {
        const auto& t = v.edits[0].tets[rng() % 4];
        Eigen::Vector4d b;
        for (int k = 0; k < 4; ++k) b[k] = 1 + double(rng() % 100);
        b /= b.sum();
        VolumePoint p;
        p.position.setZero();
        for (int k = 0; k < 4; ++k) p.position += b[k] * v.edits[0].positions[t[k]];
        pts.push_back(p);
    }
    const auto serial = map.to_output(pts);
    const size_t forward = map.stats().through_failed;
    REQUIRE(forward == pts.size());
    map.to_input(serial);
    const size_t backward = map.stats().through_failed - forward; // not those the collapse took
    REQUIRE(backward > 0);
    const int n_threads = 8, calls = 5;
    std::vector<std::thread> threads;
    std::atomic<size_t> different{0};
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&]() {
            for (int c = 0; c < calls; ++c) {
                const auto there = map.to_output(pts);
                const auto back = map.to_input(there);
                for (size_t i = 0; i < pts.size(); ++i) {
                    different += there[i].position != serial[i].position ||
                                 there[i].region != serial[i].region;
                }
                map.build_all();
                (void)map.stats();
            }
        });
    }
    for (auto& t : threads) t.join();
    CHECK(different == 0);
    const VolumeMapStats st = map.stats();
    CHECK(st.built == 1);
    CHECK(st.failed == 1);
    REQUIRE(st.failures.size() == 1);
    CHECK(st.failures.begin()->second == 1);
    CHECK(st.through_failed == (forward + backward) * (1 + n_threads * calls));
}

TEST_CASE("volume-map-cache", "[volume_map]")
{
    // The maps built are kept for later calls up to the cache's bytes, the least recently used
    // dropped past them, and a map maps the same whatever it keeps.
    const history::SurfaceHistory h = square_history();
    const history::VolumeHistory v = square_volume(h);
    std::vector<VolumePoint> pts;
    for (const auto& t : v.edits[0].tets) {
        VolumePoint p;
        p.position.setZero();
        for (int k = 0; k < 4; ++k) p.position += 0.25 * v.edits[0].positions[t[k]];
        pts.push_back(p);
    }
    const VolumeMap kept(h, v);
    const auto want = kept.to_output(pts);
    CHECK(kept.stats().kept == 1);
    CHECK(kept.stats().kept_bytes > 0);
    for (const size_t bytes : {size_t(0), size_t(1), kept.stats().kept_bytes}) {
        VolumeMapOptions o;
        o.cache_bytes = bytes;
        const VolumeMap map(h, v, o);
        for (int call = 0; call < 3; ++call) {
            const auto there = map.to_output(pts);
            for (size_t i = 0; i < pts.size(); ++i) CHECK(there[i].position == want[i].position);
        }
        CHECK(map.stats().built == 1);
        CHECK(map.stats().kept == (bytes >= kept.stats().kept_bytes ? 1 : 0));
    }
    CHECK(kept.op_kinds(0) == std::vector<std::string>{"move", "move"});

    // Points far from the operations, however far, are in none, and leave the others' results
    // as they are.
    std::vector<VolumePoint> far = pts;
    far.push_back({Eigen::Vector3d(1e300, 0, 0), 0});
    far.push_back({Eigen::Vector3d(-1e308, 1e308, 0), 1});
    far.push_back({Eigen::Vector3d(0.5, 0.5, 1e9), 1});
    const auto there = kept.to_output(far);
    for (size_t i = 0; i < pts.size(); ++i) CHECK(there[i].position == want[i].position);
    for (size_t i = pts.size(); i < far.size(); ++i) CHECK(there[i].position == far[i].position);
}

TEST_CASE("volume-map-non-finite", "[volume_map]")
{
    // A point that is not a number is passed by, whatever else is mapped with it: a rational of a
    // NaN or an infinity is a floating point exception in GMP.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const Eigen::Vector3d a(0, 0, 0), b(1, 0, 0), c(0, 1, 0), d(0, 0, 1);
    CHECK_FALSE(volume::exact_barycentric(Eigen::Vector3d(nan, 0, 0), a, b, c, d).allFinite());
    CHECK_FALSE(volume::exact_barycentric(Eigen::Vector3d(0, inf, 0), a, b, c, d).allFinite());
    CHECK_FALSE(volume::exact_barycentric(a, Eigen::Vector3d(nan, 0, 0), b, c, d).allFinite());
    const volume::Tets T = {{{0, 1, 2, 3}}};
    const volume::Positions X = {a, b, c, d};
    const auto any = [](size_t) { return true; };
    CHECK_FALSE(volume::locate_in(T, X, Eigen::Vector3d(nan, 0.1, 0.1), any));
    CHECK(volume::locate_in(T, X, Eigen::Vector3d(0.1, 0.1, 0.1), any));
    // Within the map, a value computed in doubles and taken as exact that is not a number (a
    // degenerate pair's) is a Fail, which the map counts against that point alone
    // (through_failed), not the Rational's error, which would end the call for every point.
    CHECK_THROWS_AS(volume::to_q(nan), volume::Fail);
    CHECK_THROWS_AS(volume::to_q(Eigen::Vector3d(0.5, -inf, 0)), volume::Fail);
    CHECK(volume::to_q(0.5) == wmtk::Rational(0.5));

    const history::SurfaceHistory h = square_history();
    const VolumeMap map(h, square_volume(h));
    std::vector<VolumePoint> pts = {
        {Eigen::Vector3d(0.5, 0.4, 0.3), 1},
        {Eigen::Vector3d(nan, 0.4, 0.3), 1},
        {Eigen::Vector3d(0.5, inf, -inf), 1},
        {},
        {Eigen::Vector3d(0.5, 0.4, -0.3), 0}};
    for (const bool forward : {true, false}) {
        const auto out = forward ? map.to_output(pts) : map.to_input(pts);
        REQUIRE(out.size() == pts.size());
        CHECK(out[0].position.allFinite());
        CHECK(std::isnan(out[1].position[0]));
        CHECK(std::isinf(out[2].position[1]));
        CHECK(std::isnan(out[3].position[2]));
        CHECK(out[4].position.allFinite());
    }

    TetMeshData m;
    m.vertices = {a, b, c, d};
    m.tets = {{{0, 1, 2, 3}}};
    m.groups = {0};
    m.group_sets = {{}};
    const TetLocator locator(std::make_shared<const TetMeshData>(m));
    CHECK(locator.locate(Eigen::Vector3d(0.1, 0.1, 0.1)).first == 0);
    CHECK(locator.locate(Eigen::Vector3d(nan, 0.1, 0.1)).first == -1);
    CHECK(locator.locate(Eigen::Vector3d(0.1, inf, 0.1)).first == -1);
    CHECK(locator.locate(Eigen::Vector3d(0.1, 1e300, 0.1)).first == -1);
}

TEST_CASE("volume-q-combine", "[volume_map]")
{
    // The point of exact weights at exact corners, normalized; weights summing to zero are no
    // point, a Fail -- the point's or the pair's whose weights they are -- not the origin, which
    // would stand for one. Up to 8 corners and past them (two ways of computing it).
    using Q = wmtk::Rational;
    std::vector<volume::QPoint> P;
    for (int k = 0; k < 9; ++k) P.push_back(volume::to_q(Eigen::Vector3d(k + 1, 2 * k, -k)));
    const auto combine = [&](const std::vector<double>& w) {
        std::array<Q, 3> w3;
        std::array<const volume::QPoint*, 3> c3;
        std::array<Q, 9> w9;
        std::array<const volume::QPoint*, 9> c9;
        for (size_t k = 0; k < 9; ++k) {
            w9[k] = Q(k < w.size() ? w[k] : 0.);
            c9[k] = &P[k];
            if (k < 3) {
                w3[k] = w9[k];
                c3[k] = &P[k];
            }
        }
        return w.size() <= 3 ? volume::q_combine(w3, c3) : volume::q_combine(w9, c9);
    };
    const volume::QPoint want = volume::to_q(Eigen::Vector3d(2.5, 3, -1.5)); // (P[0] + 3 P[2]) / 4
    for (const auto& w : {std::vector<double>{1, 0, 3}, std::vector<double>{1, 0, 3, 0}}) {
        const volume::QPoint y = combine(w);
        CHECK((y[0] == want[0] && y[1] == want[1] && y[2] == want[2]));
    }
    for (const auto& w :
         {std::vector<double>{0, 0, 0},
          std::vector<double>{1, -1, 0},
          std::vector<double>{0, 0, 0, 0},
          std::vector<double>{1, 0, 0, 0, 0, 0, 0, 0, -1}}) {
        CHECK_THROWS_AS(combine(w), volume::Fail);
    }
}

namespace {

/// n^3 cubes of side 1/n, six tets each (Kuhn), every one the right way round, in the group
/// set {} -- or, with `split`, those with x > 1/2 in {"right"}.
TetMeshData kuhn_cube(const int n, const bool split = false)
{
    TetMeshData m;
    const auto id = [n](int x, int y, int z) { return uint64_t((x * (n + 1) + y) * (n + 1) + z); };
    for (int x = 0; x <= n; ++x) {
        for (int y = 0; y <= n; ++y) {
            for (int z = 0; z <= n; ++z) m.vertices.emplace_back(x, y, z);
        }
    }
    for (auto& v : m.vertices) v /= n;
    const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    m.group_sets = split ? std::vector<std::set<std::string>>{{}, {"right"}}
                         : std::vector<std::set<std::string>>{{}};
    for (int x = 0; x < n; ++x) {
        for (int y = 0; y < n; ++y) {
            for (int z = 0; z < n; ++z) {
                for (const auto& p : perms) {
                    int c[3] = {x, y, z};
                    std::array<uint64_t, 4> t;
                    t[0] = id(c[0], c[1], c[2]);
                    for (int k = 0; k < 3; ++k) {
                        ++c[p[k]];
                        t[k + 1] = id(c[0], c[1], c[2]);
                    }
                    const auto& V = m.vertices;
                    if (volume::orient(V[t[0]], V[t[1]], V[t[2]], V[t[3]]) < 0) {
                        std::swap(t[2], t[3]);
                    }
                    m.tets.push_back(t);
                    m.groups.push_back(split && 2 * x >= n ? 1 : 0);
                }
            }
        }
    }
    return m;
}

} // namespace

TEST_CASE("volume-tet-locator", "[volume_map]")
{
    const TetMeshData m = kuhn_cube(5, true);
    const TetLocator locator(std::make_shared<const TetMeshData>(m));
    std::mt19937 rng(11);
    const auto u = [&rng]() { return double(rng() % 100000) / 100000; };
    // On the box's faces, and a rounding out of them: every one has a tet, its coordinates
    // putting it back to a rounding.
    size_t found = 0, n = 0, back = 0;
    for (int i = 0; i < 3000; ++i) {
        const int axis = int(rng() % 3), side = int(rng() % 2);
        Eigen::Vector3d p(u(), u(), u());
        p[axis] = side;
        for (const int ulps : {0, 1, 4}) {
            Eigen::Vector3d q = p;
            for (int k = 0; k < ulps; ++k) q[axis] = std::nextafter(q[axis], side ? 2. : -1.);
            const auto [t, b] = locator.locate(q);
            ++n;
            if (t < 0) continue;
            ++found;
            Eigen::Vector3d x = Eigen::Vector3d::Zero();
            for (int k = 0; k < 4; ++k) x += b[k] * m.vertices[m.tets[size_t(t)][k]];
            back += (x - q).norm() < 1e-12;
        }
    }
    CHECK(found == n);
    CHECK(back == n);
    // Farther out, nothing.
    CHECK(locator.locate(Eigen::Vector3d(0.5, 0.5, 1 + 1e-6)).first == -1);
    CHECK(locator.locate(Eigen::Vector3d(-1e-6, 0.5, 0.5)).first == -1);
    // A point on the face between the groups is in both, and found in the one asked for.
    for (int i = 0; i < 200; ++i) {
        const Eigen::Vector3d p(0.6, u(), u());
        for (const uint32_t g : {0u, 1u}) {
            const auto [t, b] = locator.locate(p, g);
            REQUIRE(t >= 0);
            CHECK(m.groups[size_t(t)] == g);
            CHECK(locator.in_group(p, g));
        }
    }
    CHECK_FALSE(locator.in_group(Eigen::Vector3d(0.1, 0.5, 0.5), 1));
    // A mesh with no tets has none to find.
    CHECK(
        TetLocator(std::make_shared<const TetMeshData>()).locate(Eigen::Vector3d::Zero()).first ==
        -1);
}

TEST_CASE("volume-read-tet-msh", "[volume_map]")
{
    const TetMeshData cube = kuhn_cube(2);
    MeshData m;
    m.V.resize(Eigen::Index(cube.vertices.size()), 3);
    for (size_t v = 0; v < cube.vertices.size(); ++v) {
        m.V.row(Eigen::Index(v)) = cube.vertices[v].transpose();
    }
    auto& T = m.cells[CellType::Tetrahedron].connectivity;
    T.resize(Eigen::Index(cube.tets.size()) + 1, 4);
    for (size_t t = 0; t < cube.tets.size(); ++t) {
        for (int k = 0; k < 4; ++k) T(Eigen::Index(t), k) = int64_t(cube.tets[t][k]);
    }
    T.row(T.rows() - 1) = T.row(3); // a tet twice: two rows, two tets
    SECTION("io::write_mesh, groups in tags columns (simwild)")
    {
        // two tags, the untagged tets "ambient", as io::collect_tags labels them: some tets in
        // both tags, none in ambient beside a tag (the contract io::read_cell_tags checks)
        DataMatrix<uint8_t> tags = DataMatrix<uint8_t>::Zero(T.rows(), 3);
        for (Eigen::Index r = 0; r < T.rows(); ++r) {
            tags(r, r % 3) = 1;
            if (r % 5 == 0 && r % 3 != 2) tags(r, 1) = 1;
        }
        m.cells[CellType::Tetrahedron].attributes["tags"] = {tags, {"tag_0", "tag_1", "ambient"}};
        const std::string path = temp_path("write_mesh") + ".msh";
        io::write_mesh(path, m);
        const TetMeshData d = read_tet_msh(path);
        const MeshData r = io::read_mesh(path);
        std::filesystem::remove(path);
        // the rows io::read_mesh gives, in order, each with its groups
        const auto& R = r.cells.at(CellType::Tetrahedron).connectivity;
        REQUIRE(d.tets.size() == size_t(R.rows()));
        REQUIRE(d.tets.size() == size_t(T.rows()));
        for (size_t t = 0; t < d.tets.size(); ++t) {
            for (int k = 0; k < 4; ++k) CHECK(d.tets[t][k] == uint64_t(T(Eigen::Index(t), k)));
            std::set<std::string> want;
            const char* names[3] = {"tag_0", "tag_1", "ambient"};
            for (int j = 0; j < 3; ++j) {
                if (tags(Eigen::Index(t), j)) want.insert(names[j]);
            }
            CHECK(d.group_sets[d.groups[t]] == want);
        }
        CHECK(tet_mesh_data(m).tets == d.tets);
    }
    SECTION("MshData, no groups (tetwild)")
    {
        wmtk::MshData msh;
        msh.add_tet_vertices(cube.vertices.size(), [&](size_t k) { return cube.vertices[k]; });
        msh.add_tets(cube.tets.size(), [&](size_t k) {
            std::array<size_t, 4> t;
            for (int c = 0; c < 4; ++c) t[c] = size_t(cube.tets[k][c]);
            return t;
        });
        msh.add_tet_attribute<1>("t energy", [](size_t) { return 1.; });
        const std::string path = temp_path("mshdata") + ".msh";
        msh.save(path, true);
        const TetMeshData d = read_tet_msh(path);
        std::filesystem::remove(path);
        CHECK(d.tets == cube.tets);
        CHECK(d.vertices == cube.vertices);
        REQUIRE(d.group_sets.size() == 1);
        CHECK(d.group_sets[0].empty());
    }
    SECTION("a tet once per group (the older layout)")
    {
        // io::read_mesh makes each tet one row with all its groups, and so does read_tet_msh
        const std::string path = std::string(WMTK_DATA_DIR) + "/models/double_sphere.msh";
        const TetMeshData d = read_tet_msh(path);
        const MeshData r = io::read_mesh(path);
        CHECK(d.tets.size() == size_t(r.cells.at(CellType::Tetrahedron).connectivity.rows()));
        std::set<std::array<uint64_t, 4>> distinct;
        for (auto t : d.tets) {
            std::sort(t.begin(), t.end());
            distinct.insert(t);
        }
        CHECK(distinct.size() == d.tets.size());
        CHECK(d.group_sets.size() > 1);
    }
}

namespace {

/// The tets of a collapse of mesh vertex 10 into 11, as TetMesh captures them: the stars of
/// both before, of 11 after. Vertices 10..15 at the five points and one more; 12 is on the
/// surface as surface vertex 7. `base` is added to the mesh ids.
std::pair<history::VolumeCapture, history::VolumeCapture> collapse_captures(const size_t base = 0)
{
    const auto id = [base](size_t v) { return v + base; };
    history::VolumeCapture b, a;
    b.tets = {
        {{id(10), id(11), id(12), id(13)}},
        {{id(10), id(12), id(14), id(13)}},
        {{id(11), id(12), id(13), id(15)}}};
    b.tags = {{1}, {1, 3}, {}};
    b.vertices = {id(10), id(11), id(12), id(13), id(14), id(15)};
    b.positions = {kFive[0], kFive[1], kFive[2], kFive[3], kFive[4], {2, 2, 2}};
    b.surface = {
        history::kNoVertex,
        history::kNoVertex,
        7,
        history::kNoVertex,
        history::kNoVertex,
        history::kNoVertex};
    a.tets = {{{id(11), id(12), id(14), id(13)}}, {{id(11), id(12), id(13), id(15)}}};
    a.tags = {{3, 1}, {}};
    a.vertices = {id(11), id(12), id(13), id(14), id(15)};
    a.positions = {kFive[1], kFive[2], kFive[3], kFive[4], {2, 2, 2}};
    a.surface = {history::kNoVertex, 8, history::kNoVertex, history::kNoVertex, history::kNoVertex};
    return {b, a};
}

} // namespace

TEST_CASE("volume-recorder", "[volume_map]")
{
    const auto [before, after] = collapse_captures();
    SECTION("a commit, its tets after derived")
    {
        history::VolumeRecorder r;
        r.commit(history::VolumeOp::collapse, {{3, 5}}, {10, 11}, before, after);
        r.commit(history::VolumeOp::collapse, {{6, 6}}, {10, 11}, before, after); // no edit
        REQUIRE(r.size() == 1);
        const history::VolumeHistory h = r.history();
        REQUIRE(h.edits.size() == 1);
        const history::VolumeEdit& e = h.edits[0];
        CHECK(e.first_edit == 3);
        CHECK(e.n_edits == 2);
        CHECK(e.positions == before.positions);
        CHECK(e.surface_before == before.surface);
        CHECK(e.surface_after[2] == 8);
        CHECK(e.surface_after[0] == history::kNoVertex); // gone
        CHECK(e.op_vertices == std::vector<uint32_t>{0, 1});
        // regions by tag set, in the order they come; the tets after: the star of 11
        CHECK(h.regions == std::vector<std::vector<int64_t>>{{1}, {1, 3}, {}});
        CHECK(e.regions == std::vector<uint32_t>{0, 1, 2});
        CHECK(e.removed == std::vector<uint32_t>{0, 1});
        std::vector<uint32_t> ra;
        const auto ta = e.tets_after(&ra);
        REQUIRE(ta.size() == 2);
        CHECK(ra == std::vector<uint32_t>{2, 1});

        // The same tets as a swap are not derivable: removed and added are written out, and
        // read back the same.
        history::VolumeRecorder s;
        s.commit(history::VolumeOp::swap_32, {{3, 5}}, {}, before, after);
        CHECK(s.bytes() > r.bytes());
        std::vector<uint32_t> sa;
        CHECK(s.history().edits[0].tets_after(&sa) == ta);
        CHECK(sa == ra);
    }
    SECTION("ids that last through a renumbering")
    {
        history::VolumeRecorder r;
        r.commit(history::VolumeOp::collapse, {{0, 1}}, {10, 11}, before, after);
        const size_t one = r.bytes();
        // The mesh renumbers: v -> v + 100. The same vertices, where they were: the second edit
        // has the first's ids, and writes no position again.
        std::vector<size_t> old_to_new(16, size_t(-1));
        for (size_t v = 10; v < 16; ++v) old_to_new[v] = v + 100;
        r.renumber(old_to_new);
        const auto [b2, a2] = collapse_captures(100);
        r.commit(history::VolumeOp::collapse, {{1, 2}}, {110, 111}, b2, a2);
        const auto h = r.history();
        REQUIRE(h.edits.size() == 2);
        CHECK(h.edits[1].vertices == h.edits[0].vertices);
        CHECK(r.bytes() - one <= one - 6 * 24); // six positions of 24 bytes fewer
        // a vertex the renumbering drops is a new one when it comes back
        std::vector<size_t> drop(116, size_t(-1));
        for (size_t v = 111; v < 116; ++v) drop[v] = v - 100;
        r.renumber(drop);
        const auto [b3, a3] = collapse_captures();
        r.commit(history::VolumeOp::collapse, {{2, 3}}, {10, 11}, b3, a3);
        const auto g = r.history();
        CHECK(g.edits[2].vertices[0] != g.edits[0].vertices[0]);
        CHECK(g.edits[2].vertices[1] == g.edits[0].vertices[1]);
    }
    SECTION("commits from several threads")
    {
        // Each thread its own vertices and surface edits; read back, the edits are in surface
        // edit order, each as committed.
        history::VolumeRecorder r;
        const int n_threads = 8, per_thread = 50;
        std::vector<std::thread> threads;
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back([&r, t]() {
                for (int i = 0; i < per_thread; ++i) {
                    const size_t first = size_t(i * n_threads + t);
                    auto [b, a] = collapse_captures(size_t(first) * 16);
                    for (auto& x : b.positions) x[0] += double(first);
                    for (auto& x : a.positions) x[0] += double(first);
                    r.commit(
                        history::VolumeOp::collapse,
                        {{first, first + 1}},
                        {first * 16 + 10, first * 16 + 11},
                        b,
                        a);
                }
            });
        }
        for (auto& t : threads) t.join();
        const auto h = r.history();
        REQUIRE(h.edits.size() == size_t(n_threads * per_thread));
        for (size_t k = 0; k < h.edits.size(); ++k) {
            CHECK(h.edits[k].first_edit == k);
            CHECK(h.edits[k].positions[5] == Eigen::Vector3d(2. + double(k), 2, 2));
            CHECK(h.edits[k].removed.size() == 2);
        }
        CHECK(h.regions.size() == 3);
    }
}

TEST_CASE("volume-chebyshev", "[volume_map]")
{
    // The unit cube's faces: the farthest point from all of them is its centre, at 1/2.
    std::vector<Eigen::Vector3d> N;
    std::vector<double> b;
    for (int k = 0; k < 3; ++k) {
        N.push_back(Eigen::Vector3d::Unit(k));
        b.push_back(1);
        N.push_back(-Eigen::Vector3d::Unit(k));
        b.push_back(0);
    }
    const auto r = volume::chebyshev(N, b, Eigen::Vector3d(5, -3, 2), 10, 10);
    REQUIRE(r);
    CHECK(std::abs(r->second - 0.5) < 1e-12);
    CHECK((r->first - Eigen::Vector3d::Constant(0.5)).norm() < 1e-12);
}

TEST_CASE("volume-spherical-fallback", "[volume_map]")
{
    // A cone from the origin over a band of the sphere around the equator, 300 degrees of it:
    // valid, but no point sees all its faces from inside, so the radial map cannot use it. The
    // spherical fallback keeps every vertex's distance from the apex and lays its direction out
    // again: a valid cone, star-shaped about a point next to the apex.
    using namespace volume;
    const int m = 30;
    Positions P = {Eigen::Vector3d::Zero()};
    for (int k = 0; k <= m; ++k) {
        const double phi = 300. / 180 * M_PI * k / m;
        const double r = 1 + 0.3 * std::sin(3 * phi); // radii vary
        P.push_back(r * Eigen::Vector3d(std::cos(phi), std::sin(phi), -0.2).normalized());
        P.push_back(r * Eigen::Vector3d(std::cos(phi), std::sin(phi), 0.2).normalized());
    }
    Tets T;
    for (int k = 0; k < m; ++k) {
        const Vid a0 = Vid(1 + 2 * k), b0 = a0 + 1, a1 = a0 + 2, b1 = a0 + 3;
        T.push_back({{0, a0, a1, b0}});
        T.push_back({{0, b0, a1, b1}});
    }
    const auto real = StarPatch::make(T, P);
    REQUIRE(real);
    CHECK_FALSE(centre_of(*real));

    const auto Q = spherical(T, P);
    REQUIRE(Q);
    const auto S = StarPatch::make(T, *Q);
    REQUIRE(S);
    const auto c = centre_of(*S);
    REQUIRE(c);
    CHECK(S->sees_all(*c));
    auto Sc = *S;
    REQUIRE(place_centre(Sc));
    CHECK(boundary_winding(Sc) == 1);
    CHECK((*Q)[0] == P[0]); // the apex stays
}

TEST_CASE("volume-spherical-winding-twice-rejected", "[volume_map]")
{
    // A 6-sector cone whose boundary winds twice (4*pi) around its axis: every tet has strictly
    // positive volume, StarPatch::make() succeeds, and sees_all() passes from an interior centre,
    // yet the boundary self-intersects with winding number 2. boundary_winding() must detect this
    // (returning 2 != 1), while spherical() and bowl() produce valid winding-1 embeddings.
    using namespace volume;
    Positions P;
    P.push_back(Eigen::Vector3d(0.0, 0.0, 0.0)); // 0: boundary apex
    P.push_back(Eigen::Vector3d(0.0, 0.0, 1.5)); // 1: interior link vertex
    for (int k = 0; k < 6; ++k) {
        const double theta = 4.0 * M_PI * k / 6.0;
        const double r = 1.0 + 0.05 * k;
        P.push_back(Eigen::Vector3d(r * std::cos(theta), r * std::sin(theta), 1.0));
    }
    Tets T;
    for (int k = 0; k < 6; ++k) {
        const Vid a = Vid(2 + k), b = Vid(2 + (k + 1) % 6);
        T.push_back({{0, 1, a, b}});
    }

    auto S = StarPatch::make(T, P);
    REQUIRE(S);
    REQUIRE(place_centre(*S));
    CHECK(S->sees_all(S->centre()));
    CHECK(boundary_winding(*S) == 2);

    const auto Q_sph = spherical(T, P);
    REQUIRE(Q_sph);
    auto S_sph = StarPatch::make(T, *Q_sph);
    REQUIRE(S_sph);
    REQUIRE(place_centre(*S_sph));
    CHECK(boundary_winding(*S_sph) == 1);

    const auto Q_bowl = bowl(T, P);
    REQUIRE(Q_bowl);
    auto S_bowl = StarPatch::make(T, *Q_bowl);
    REQUIRE(S_bowl);
    REQUIRE(place_centre(*S_bowl));
    CHECK(boundary_winding(*S_bowl) == 1);

    const auto Q_conv = convex(T, P);
    REQUIRE(Q_conv);
    auto S_conv = StarPatch::make(T, *Q_conv);
    REQUIRE(S_conv);
    REQUIRE(place_centre(*S_conv));
    CHECK(boundary_winding(*S_conv) == 1);
}

TEST_CASE("volume-map-preserves-more-than-four-tail-terms", "[volume_map]")
{
    // Three smooth operations:
    //   1) tet A squashes v3 in z by 2^-260;
    //   2) tet A lifts v1=(3,0,0) to (3,0,1), mapping p=(1, 0.25, 0.25) to (1, 0.25, 1/3 + 2^-262)
    //      which needs >= 6 tail terms to retain the 2^-262 component;
    //   3) an enclosing tet B with side length 6 moves its apex slightly, so inside B the point's
    //      z-barycentric coordinate is 2/9 + 2^-262/6 (non-dyadic).
    // On to_input(), capping starting precision to 4 tail terms (K = 5 doubles) rounds that
    // barycentric coordinate to ~265 bits after op 3, losing the 2^-262 offset before op 1
    // expands it by 2^260, while the internal self-check contracts the error back by 2^-260 and
    // accepts silently.
    using namespace wmtk::history;

    const std::vector<Eigen::Vector3d> pA = {
        {0.0, 0.0, 0.0},
        {3.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    const std::vector<Eigen::Vector3d> pB = {
        {-1.0, -1.0, -1.0},
        {5.0, -1.0, -1.0},
        {-1.0, 5.0, -1.0},
        {-1.0, -1.0, 5.0},
    };
    const double h = std::ldexp(1.0, -260);
    const Eigen::Vector3d v3_1(0.0, 0.0, h);
    const Eigen::Vector3d v1_2(3.0, 0.0, 1.0);
    const Eigen::Vector3d v7_3(-1.0, -1.0, 5.5);

    SurfaceHistory sh;
    sh.vertices = pA;
    sh.vertices.insert(sh.vertices.end(), pB.begin(), pB.end());
    sh.faces = {
        {0, 2, 1},
        {0, 1, 3},
        {1, 2, 3},
        {2, 0, 3},
        {4, 6, 5},
        {4, 5, 7},
        {5, 6, 7},
        {6, 4, 7},
    };
    sh.vertex_alive.assign(8, 1);
    sh.face_alive.assign(8, 1);
    const auto add_move = [&](const uint64_t vid, const Eigen::Vector3d& pos) {
        Edit se;
        se.kind = EditKind::move_vertices;
        se.moves.push_back(VertexMove{vid, pos, Eigen::Vector3d::Zero()});
        sh.edits.push_back(se);
    };
    add_move(3, v3_1);
    add_move(1, v1_2);
    add_move(7, v7_3);

    VolumeHistory vh;
    vh.regions = {{0}};
    vh.surface = surface_key(sh);
    std::vector<Eigen::Vector3d> curA = pA;
    const auto add_vol_move = [&](const size_t edit_idx,
                                  const std::vector<uint64_t>& vids,
                                  std::vector<Eigen::Vector3d>& cur,
                                  const uint32_t local_v,
                                  const Eigen::Vector3d& dst) {
        VolumeEdit ve;
        ve.op = VolumeOp::smooth;
        ve.first_edit = edit_idx;
        ve.n_edits = 1;
        ve.vertices = vids;
        ve.positions = cur;
        ve.surface_before = vids;
        ve.surface_after = vids;
        ve.moved = {{local_v, dst}};
        ve.tets = {{{0, 1, 2, 3}}};
        ve.regions = {0};
        ve.op_vertices = {local_v};
        vh.edits.push_back(ve);
        cur[local_v] = dst;
    };
    add_vol_move(0, {0, 1, 2, 3}, curA, 3, v3_1);
    add_vol_move(1, {0, 1, 2, 3}, curA, 1, v1_2);
    std::vector<Eigen::Vector3d> curB = pB;
    add_vol_move(2, {4, 5, 6, 7}, curB, 3, v7_3);

    VolumeMap vm(sh, vh);
    vm.build_all();
    REQUIRE(vm.stats().built == 3);
    REQUIRE(vm.stats().failed == 0);

    VolumePoint pt;
    pt.position = Eigen::Vector3d(1.0, 0.25, 0.25);
    const auto there = vm.to_output({pt});
    REQUIRE(there.size() == 1);
    REQUIRE(there[0].tail.size() >= 5);

    const auto back = vm.to_input(there);
    REQUIRE(back.size() == 1);
    CHECK(vm.stats().uncertified == 0);
    CHECK((back[0].position - pt.position).norm() < 1e-12);
}

TEST_CASE("volume-map-certify-catches-double-blind-spot", "[volume_map]")
{
    // Two smooth ops at exact double vertices: a z-sliver (h = 2^-50) shearing x by +0.5 above a
    // stationary neighbor, followed by an enclosing tet shifting z by +2/5. Rounded to one double,
    // double(0.4) - 2/5 falls inside the sliver (true inverse error ~0.0625), but plain-double
    // (K = 0) self-check cancels 0.4 - 0.4 = 0 and falsely certifies tail = 0.
    using namespace wmtk::history;

    const double h = std::ldexp(1.0, -50);
    const std::vector<Eigen::Vector3d> pA = {
        {0.0, 0.0, 0.0},
        {2.0, 0.0, 0.0},
        {0.0, 2.0, 0.0},
        {0.0, 0.0, h},
        {0.0, 0.0, -1.0},
    };
    const std::vector<Eigen::Vector3d> pB = {
        {-1.0, -1.0, -1.0},
        {4.0, -1.0, -1.0},
        {-1.0, 3.0, -1.0},
        {-1.0, -1.0, 3.0},
    };
    const Eigen::Vector3d v3_dst(0.5, 0.0, h);
    const Eigen::Vector3d v6_dst(4.0, -1.0, 0.0);

    SurfaceHistory sh;
    sh.vertices = pA;
    sh.vertices.insert(sh.vertices.end(), pB.begin(), pB.end());
    // Boundary faces of the two-tet bipyramid (0..4) and of tet B (5..8)
    sh.faces = {
        {0, 1, 3},
        {1, 2, 3},
        {2, 0, 3},
        {0, 4, 1},
        {1, 4, 2},
        {2, 4, 0},
        {5, 7, 6},
        {5, 6, 8},
        {6, 7, 8},
        {7, 5, 8},
    };
    sh.vertex_alive.assign(9, 1);
    sh.face_alive.assign(10, 1);
    const auto add_move = [&](const uint64_t vid, const Eigen::Vector3d& pos) {
        Edit se;
        se.kind = EditKind::move_vertices;
        se.moves.push_back(VertexMove{vid, pos, Eigen::Vector3d::Zero()});
        sh.edits.push_back(se);
    };
    add_move(3, v3_dst);
    add_move(6, v6_dst);

    VolumeHistory vh;
    vh.regions = {{0}};
    vh.surface = surface_key(sh);
    {
        VolumeEdit ve;
        ve.op = VolumeOp::smooth;
        ve.first_edit = 0;
        ve.n_edits = 1;
        ve.vertices = {0, 1, 2, 3, 4};
        ve.positions = pA;
        ve.surface_before = {0, 1, 2, 3, 4};
        ve.surface_after = {0, 1, 2, 3, 4};
        ve.moved = {{3, v3_dst}};
        ve.tets = {{{0, 1, 2, 3}}, {{0, 2, 1, 4}}};
        ve.regions = {0, 0};
        ve.op_vertices = {3};
        vh.edits.push_back(ve);
    }
    {
        VolumeEdit ve;
        ve.op = VolumeOp::smooth;
        ve.first_edit = 1;
        ve.n_edits = 1;
        ve.vertices = {5, 6, 7, 8};
        ve.positions = pB;
        ve.surface_before = {5, 6, 7, 8};
        ve.surface_after = {5, 6, 7, 8};
        ve.moved = {{1, v6_dst}};
        ve.tets = {{{0, 1, 2, 3}}};
        ve.regions = {0};
        ve.op_vertices = {1};
        vh.edits.push_back(ve);
    }

    VolumeMap vm(sh, vh);
    vm.build_all();
    REQUIRE(vm.stats().built == 2);
    REQUIRE(vm.stats().failed == 0);

    VolumePoint pt;
    pt.position = Eigen::Vector3d(1.0, 0.25, std::ldexp(1.0, -105));
    const auto there = vm.to_output({pt});
    REQUIRE(there.size() == 1);
    CHECK(vm.stats().uncertified == 0);

    // High-accuracy inverse (min_level >= 1, K >= 2) to measure true source-space error.
    // Do not require !there[0].tail.empty(): because store() truncates *fin_hi toward zero via
    // mpq_get_d(), the rounded double position already lands on the stationary side of z = 0
    // (true_back error ~2.2e-16), so platforms with FMA (e.g. AppleClang ARM64) legitimately
    // certify L = 0 without adding a tail, whereas the pre-fix code fails true_back by ~0.0625.
    VolumeMapOptions exact_opts;
    exact_opts.source_accuracy = 1e-20;
    VolumeMap vm_exact(sh, vh, exact_opts);
    const auto true_back = vm_exact.to_input(there);
    REQUIRE(true_back.size() == 1);
    CHECK((true_back[0].position - pt.position).norm() < 1e-11);
}

TEST_CASE("volume-map-collapse-sliver-certify-blind-spot", "[volume_map]")
{
    // Extracted from Thingi10K 67821 refine op 101 (region 1, 14 tets, edge collapse 10 -> 8
    // incident to a sliver tet {0, 2, 10, 8} of det6 ~ 3.55e-14). The query point lies strictly
    // outside the patch (min exact barycentric ~ -2.59e-17), so the true forward map leaves it
    // stationary. Without higher-precision certification, plain-double locate admits it into the
    // sliver and moves it by ~7.75e-8 while certifying it symmetrically with uncertified == 0.
    using namespace wmtk::history;

    const std::vector<Eigen::Vector3d> P = {
        {0x1.9ba708db1f2c5p+0, 0x1.d57d2cb9e2f38p+0, 0x1.3e5ddc8c6f596p+0},
        {0x1.356b35bd7d4ffp+1, 0x1.98ba2dfd2fddfp-3, 0x1.f5c792a0a2b00p-2},
        {0x1.e000000000000p+1, 0x1.7df7dffab18f6p+0, 0x1.6c606b84d39a0p+0},
        {0x1.328064452e9f0p+1, 0x1.04b5012920992p-2, 0x1.233f8c3bac954p+2},
        {0x1.e000000000000p+1, 0x1.6b53f6cd756c0p-4, 0x1.c1dd4cc54de78p+1},
        {0x1.c48c9320d9946p+0, 0x1.c48c9320d9946p+0, 0x1.a339ba9f90354p+1},
        {0x1.2ed548d5860edp+1, 0x0.0000000000000p+0, 0x1.7cfceef489798p-2},
        {0x1.669401b32b39ep+1, 0x0.0000000000000p+0, 0x1.7719012a96826p-1},
        {0x1.3ffffffffffffp+1, 0x0.0000000000000p+0, 0x1.11555fa87ba35p+1},
        {0x1.e000000000000p+1, 0x0.0000000000000p+0, 0x1.5ac3381019232p+0},
        {0x1.3ffffffffffffp+1, 0x0.0000000000000p+0, 0x1.11555fa87ba4bp+1},
        {0x1.e000000000000p+1, 0x0.0000000000000p+0, 0x1.c87332c8be186p+1},
        {0x1.e000000000000p+1, 0x0.0000000000000p+0, 0x1.97417f268d434p+1},
        {0x1.2a7dd13a564ebp+1, 0x0.0000000000000p+0, 0x1.1d55fafe71e11p+2},
    };
    const std::vector<std::array<uint32_t, 4>> tets = {
        {{1, 6, 7, 8}},
        {{3, 4, 11, 10}},
        {{3, 10, 11, 13}},
        {{2, 4, 10, 12}},
        {{2, 9, 12, 10}},
        {{2, 9, 10, 8}},
        {{3, 4, 10, 5}},
        {{2, 4, 5, 10}},
        {{4, 12, 11, 10}},
        {{0, 1, 2, 8}},
        {{0, 2, 10, 8}},
        {{0, 2, 5, 10}},
        {{1, 2, 8, 9}},
        {{1, 7, 9, 8}},
    };

    std::map<std::array<uint32_t, 3>, std::vector<uint32_t>> opp;
    for (const auto& t : tets) {
        for (int k = 0; k < 4; ++k) {
            std::array<uint32_t, 3> f = {{t[(k + 1) % 4], t[(k + 2) % 4], t[(k + 3) % 4]}};
            std::sort(f.begin(), f.end());
            opp[f].push_back(t[k]);
        }
    }
    SurfaceHistory sh;
    sh.vertices = P;
    sh.vertex_alive.assign(P.size(), 1);
    for (const auto& [f, o] : opp) {
        if (o.size() != 1) continue;
        std::array<uint64_t, 3> g = {{f[0], f[1], f[2]}};
        if (volume::orient(P[g[0]], P[g[1]], P[g[2]], P[o[0]]) > 0) std::swap(g[1], g[2]);
        sh.faces.push_back(g);
    }
    sh.face_alive.assign(sh.faces.size(), 1);
    Edit se;
    se.kind = EditKind::collapse_edge;
    se.v = {10, 8};
    sh.edits.push_back(se);

    VolumeHistory vh;
    vh.regions = {{0}};
    vh.surface = surface_key(sh);
    VolumeEdit ve;
    ve.op = VolumeOp::collapse;
    ve.first_edit = 0;
    ve.n_edits = 1;
    for (uint64_t i = 0; i < P.size(); ++i) {
        ve.vertices.push_back(i);
        ve.surface_before.push_back(i);
        ve.surface_after.push_back(i == 10 ? kNoVertex : i);
    }
    ve.positions = P;
    ve.tets = tets;
    ve.regions.assign(tets.size(), 0);
    ve.op_vertices = {10, 8};
    for (uint32_t k = 0; k < tets.size(); ++k) {
        auto t = tets[k];
        bool has10 = false, has8 = false;
        for (const uint32_t v : t) {
            if (v == 10) has10 = true;
            if (v == 8) has8 = true;
        }
        if (has10) {
            ve.removed.push_back(k);
            if (!has8) {
                for (uint32_t& v : t) {
                    if (v == 10) v = 8;
                }
                ve.added.push_back(t);
                ve.added_regions.push_back(0);
            }
        }
    }
    vh.edits.push_back(ve);

    VolumeMap vm(sh, vh);
    vm.build_all();
    REQUIRE(vm.stats().built == 1);
    REQUIRE(vm.stats().failed == 0);

    VolumePoint pt;
    pt.position = Eigen::Vector3d(0x1.3b54d0d25b99ap+1, 0x1.332aa598431dap-4, 0x1.0caa6fb485060p+1);
    pt.region = 0;
    const auto out = vm.to_output({pt});
    REQUIRE(out.size() == 1);
    CHECK(vm.stats().uncertified == 0);
    CHECK((out[0].position - pt.position).norm() == 0.0);

    const auto back = vm.to_input(out);
    REQUIRE(back.size() == 1);
    CHECK(vm.stats().uncertified == 0);
    CHECK((back[0].position - pt.position).norm() < 1e-12);
}

TEST_CASE("volume-map-target-space-certify-67821", "[volume_map]")
{
    // Extracted from Thingi10K 67821 refine (region 0, ops 13, 14, 98, 99, 100, 101; 6 collapses,
    // 23 vertices, 32 initial tets) and query point i=0. Plain-double forward mapping drifts by
    // ~8.77e-9 in target space (~1.06e-3 in the full history) while the inverse contracts that
    // error back to ~6.3e-16 in source space, so source-only certification (even at K(0) and K(1))
    // silently accepts the wrong target position with uncertified == 0. Dual-level target-space
    // agreement catches the drift, escalates to level 1, and matches the high-precision image.
    using namespace wmtk::history;

    const std::vector<Eigen::Vector3d> P = {
        {0x1.cd19fcd71f8efp+0, -0x1.afe6d54d026d2p+0, 0x1.000c3be50db98p+0},
        {0x1.2d137dad0ebaep+1, 0x0p+0, 0x1.1685261141e8dp-1},
        {0x1.3ffffffffffffp+1, 0x0p+0, 0x1.11555fa87ba35p+1},
        {0x1.669401b32b39ep+1, 0x0p+0, 0x1.7719012a96826p-1},
        {0x1.ep+1, -0x1.f8c55281e0edp-2, 0x1.54f17e14bda8p+0},
        {0x1.4p+1, -0x1.4000126c9f927p-51, 0x1.11555fa87ba4p+1},
        {0x1.4000000000011p+1, 0x0p+0, 0x1.11555fa87ba53p+1},
        {0x1.4000000000001p+1, 0x0p+0, 0x1.11555fa87ba3fp+1},
        {0x1.ep+1, 0x0p+0, 0x1.5ac3381019232p+0},
        {0x1.3ffffffffffffp+1, 0x0p+0, 0x1.11555fa87ba4p+1},
        {0x1.3ffffffffffffp+1, 0x0p+0, 0x1.11555fa87ba4bp+1},
        {0x1.4d2d31c74d112p+1, 0x0p+0, 0x1.218e727505611p+2},
        {0x1.ep+1, 0x0p+0, 0x1.c87332c8be186p+1},
        {0x1.2a7dd13a564ebp+1, 0x0p+0, 0x1.1d55fafe71e11p+2},
        {0x1.ep+1, -0x1.66be3fc8eb8d5p+0, 0x1.183e97bcf67d5p+2},
        {0x1.0b19d40d1eeacp+1, -0x1.fed78c3583b17p-1, 0x1.062a776fbaaf8p+2},
        {0x1.34816cb029fa3p+1, 0x0p+0, 0x1.7067ffadb7a52p+2},
        {0x1.4f92917e73657p+1, 0x0p+0, 0x1.aa92fe1d7c00dp+2},
        {0x1.ep+1, 0x0p+0, 0x1.6e6f4a6cbae2dp+2},
        {0x1.ep+1, -0x1.54cc6be25ea8ap+0, 0x1.1fa3b31fb1f6p+1},
        {0x1.c48c9320d9946p+0, -0x1.c48c9320d9946p+0, 0x1.cc1d225778254p+1},
        {0x1.ep+1, 0x0p+0, 0x1.97417f268d434p+1},
        {0x1.2ed548d5860edp+1, 0x0p+0, 0x1.7cfceef489798p-2},
    };
    std::vector<std::array<uint32_t, 4>> cur_tets = {
        {{0, 1, 2, 3}},     {{0, 4, 3, 2}},     {{0, 22, 2, 3}},    {{0, 4, 2, 5}},
        {{4, 5, 0, 19}},    {{0, 19, 5, 20}},   {{4, 3, 2, 7}},     {{4, 5, 7, 2}},
        {{5, 9, 7, 2}},     {{4, 3, 7, 8}},     {{4, 5, 6, 7}},     {{4, 5, 12, 6}},
        {{4, 5, 19, 12}},   {{4, 8, 7, 6}},     {{4, 8, 6, 21}},    {{4, 21, 6, 12}},
        {{5, 7, 9, 6}},     {{5, 10, 6, 9}},    {{5, 10, 12, 6}},   {{5, 10, 11, 12}},
        {{5, 10, 13, 11}},  {{5, 14, 12, 11}},  {{5, 14, 11, 13}},  {{5, 19, 12, 14}},
        {{5, 14, 13, 15}},  {{20, 14, 5, 15}},  {{20, 19, 5, 14}},  {{14, 11, 18, 12}},
        {{14, 11, 13, 16}}, {{14, 11, 16, 17}}, {{14, 11, 17, 18}}, {{14, 15, 16, 13}},
    };
    const std::vector<std::pair<uint32_t, uint32_t>> collapses = {
        {7, 2},
        {9, 10},
        {11, 13},
        {5, 10},
        {6, 10},
        {10, 2},
    };

    std::map<std::array<uint32_t, 3>, std::vector<uint32_t>> opp;
    for (const auto& t : cur_tets) {
        for (int k = 0; k < 4; ++k) {
            std::array<uint32_t, 3> f = {{t[(k + 1) % 4], t[(k + 2) % 4], t[(k + 3) % 4]}};
            std::sort(f.begin(), f.end());
            opp[f].push_back(t[k]);
        }
    }
    SurfaceHistory sh;
    sh.vertices = P;
    sh.vertex_alive.assign(P.size(), 1);
    for (const auto& [f, o] : opp) {
        if (o.size() != 1) continue;
        std::array<uint64_t, 3> g = {{f[0], f[1], f[2]}};
        if (volume::orient(P[g[0]], P[g[1]], P[g[2]], P[o[0]]) > 0) std::swap(g[1], g[2]);
        sh.faces.push_back(g);
    }
    sh.face_alive.assign(sh.faces.size(), 1);

    VolumeHistory vh;
    vh.regions = {{0}};
    for (size_t idx = 0; idx < collapses.size(); ++idx) {
        const auto [vf, vt] = collapses[idx];
        Edit se;
        se.kind = EditKind::collapse_edge;
        se.v = {vf, vt};
        sh.edits.push_back(se);

        VolumeEdit ve;
        ve.op = VolumeOp::collapse;
        ve.first_edit = idx;
        ve.n_edits = 1;
        std::map<uint32_t, uint32_t> loc;
        auto get_l = [&](const uint32_t v) -> uint32_t {
            const auto it = loc.find(v);
            if (it != loc.end()) return it->second;
            const uint32_t id = static_cast<uint32_t>(ve.vertices.size());
            loc[v] = id;
            ve.vertices.push_back(v);
            ve.positions.push_back(P[v]);
            ve.surface_before.push_back(v);
            ve.surface_after.push_back(v == vf ? kNoVertex : v);
            return id;
        };
        for (const auto& t0 : cur_tets) {
            bool has = false;
            for (const uint32_t v : t0) {
                if (v == vf || v == vt) has = true;
            }
            if (!has) continue;
            std::array<uint32_t, 4> t;
            for (int j = 0; j < 4; ++j) t[j] = get_l(t0[j]);
            ve.tets.push_back(t);
            ve.regions.push_back(0);
        }
        const uint32_t lvf = loc[vf], lvt = loc[vt];
        ve.op_vertices = {lvf, lvt};
        for (uint32_t k = 0; k < ve.tets.size(); ++k) {
            auto t = ve.tets[k];
            bool hf = false, ht = false;
            for (const uint32_t v : t) {
                if (v == lvf) hf = true;
                if (v == lvt) ht = true;
            }
            if (hf) {
                ve.removed.push_back(k);
                if (!ht) {
                    for (uint32_t& v : t) {
                        if (v == lvf) v = lvt;
                    }
                    ve.added.push_back(t);
                    ve.added_regions.push_back(0);
                }
            }
        }
        vh.edits.push_back(ve);

        std::vector<std::array<uint32_t, 4>> next_tets;
        for (auto t : cur_tets) {
            bool hf = false, ht = false;
            for (const uint32_t v : t) {
                if (v == vf) hf = true;
                if (v == vt) ht = true;
            }
            if (hf && ht) continue;
            if (hf) {
                for (uint32_t& v : t) {
                    if (v == vf) v = vt;
                }
            }
            next_tets.push_back(t);
        }
        cur_tets = std::move(next_tets);
    }
    vh.surface = surface_key(sh);

    VolumeMap vm(sh, vh);
    vm.build_all();
    REQUIRE(vm.stats().built == 6);
    REQUIRE(vm.stats().failed == 0);

    VolumeMapOptions exact_opts;
    exact_opts.source_accuracy = 1e-20;
    VolumeMap vm_exact(sh, vh, exact_opts);

    VolumePoint pt;
    pt.position = Eigen::Vector3d(0x1.4p+1, -0x1.8fea5b6e0774fp-54, 0x1.11555fa87ba3fp+1);
    pt.region = 0;

    const auto out = vm.to_output({pt});
    const auto ref = vm_exact.to_output({pt});
    REQUIRE(out.size() == 1);
    REQUIRE(ref.size() == 1);
    CHECK(vm.stats().uncertified == 0);
    CHECK(!out[0].tail.empty());
    CHECK((out[0].position - ref[0].position).norm() < 1e-14);

    const auto back = vm.to_input(out);
    REQUIRE(back.size() == 1);
    CHECK(vm.stats().uncertified == 0);
    CHECK((back[0].position - pt.position).norm() < 1e-14);
}

TEST_CASE("volume-tracking-locate-small-tet-375264", "[volume_map]")
{
    // Tet 492 from Thingi10K 375264 (refine_history_input.msh): bounding-box size is ~8.52e-7
    // at coordinates ~(40.25, 68.37, 3.06), where 0.5 ulp(y) ~ 7.11e-15 is > 8x larger than
    // TetLocator::locate()'s 1e-9 * tet_size (~8.52e-16). A point strictly inside the tet can
    // therefore round outside the tet by > 1e-9 * tet_size, causing TetLocator::locate() to
    // return -1 (and VolumeTracking::map_points() to return kNoId) even when position + tail is
    // strictly inside or plain position is within its true rounding bound.
    using namespace wmtk::history;
    using Q = wmtk::Rational;

    const std::vector<Eigen::Vector3d> P = {
        {0x1.41fd881f1524bp+5, 0x1.1179b4220f71ap+6, 0x1.87a73b26bafd8p+1},
        {0x1.41fd881f1524p+5, 0x1.1179b42df8283p+6, 0x1.87a734282936ap+1},
        {0x1.41fd881f1526ep+5, 0x1.1179b42df8291p+6, 0x1.87a7342829513p+1},
        {0x1.41fd881f1526ep+5, 0x1.1179b42df827fp+6, 0x1.87a7342829513p+1},
    };
    const std::array<uint64_t, 4> tet = {{0, 1, 2, 3}};

    // Build single-tet MeshData with physical group tag "mat0".
    MeshData m;
    m.V.resize(4, 3);
    for (int i = 0; i < 4; ++i) m.V.row(i) = P[size_t(i)].transpose();
    CellData block;
    block.connectivity.resize(1, 4);
    for (int k = 0; k < 4; ++k) block.connectivity(0, k) = int64_t(tet[size_t(k)]);
    DataMatrix<uint8_t> tags(1, 1);
    tags(0, 0) = 1;
    block.attributes["tags"] = {tags, {"mat0"}};
    m.cells[CellType::Tetrahedron] = std::move(block);

    // 0-edit SurfaceHistory and VolumeHistory (identity map).
    SurfaceHistory sh;
    sh.vertices = P;
    sh.vertex_alive.assign(4, 1);
    constexpr int kF[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    for (int f = 0; f < 4; ++f) {
        std::array<uint64_t, 3> g = {{uint64_t(kF[f][0]), uint64_t(kF[f][1]), uint64_t(kF[f][2])}};
        if (volume::orient(P[g[0]], P[g[1]], P[g[2]], P[size_t(f)]) > 0) std::swap(g[1], g[2]);
        sh.faces.push_back(g);
    }
    sh.face_alive.assign(4, 1);

    VolumeHistory vh;
    vh.regions = {{0}};
    vh.tag_names[0] = "mat0";
    vh.surface = surface_key(sh);

    VolumeTracking vt(sh, vh, m, m);
    auto tmd = std::make_shared<TetMeshData>(tet_mesh_data(m));
    TetLocator loc(tmd);

    // Case 1 (with tail): exact rational interior point whose rounded double position falls
    // ~1.05e-14 outside tet 492 (> 1e-9 * tet_size), so plain locate() returns -1, while
    // position + tail is strictly inside.
    const Q w2 = Q(1.) / Q(1e9);
    const Q rem = Q(1.) - w2;
    const std::array<Q, 4> w = {
        {rem * Q(1.) / Q(100.),
         rem * Q(99.) / Q(200.),
         w2,
         rem - rem * Q(1.) / Q(100.) - rem * Q(99.) / Q(200.)}};
    TetPoint tp_tail;
    tp_tail.tet = 0;
    Eigen::Vector4d b_hi, b_lo;
    for (int k = 0; k < 4; ++k) {
        b_hi[k] = w[size_t(k)].to_double();
        b_lo[k] = (w[size_t(k)] - Q(b_hi[k])).to_double();
    }
    tp_tail.bary = b_hi;
    tp_tail.lo = b_lo;
    tp_tail.tail = {b_lo};

    // Confirm the precondition: plain rounded position misses locate().
    volume::QPoint xq = {{Q(0.), Q(0.), Q(0.)}};
    for (int k = 0; k < 4; ++k) {
        const auto vk = volume::to_q(P[size_t(k)]);
        for (int d = 0; d < 3; ++d) xq[d] = xq[d] + w[size_t(k)] * vk[d];
    }
    const Eigen::Vector3d pos_rounded = volume::to_d(xq);
    REQUIRE(loc.locate(pos_rounded, 0).first < 0);

    const auto out_tail = vt.to_output({tp_tail});
    REQUIRE(out_tail.size() == 1);
    REQUIRE(out_tail[0].tet == 0);
    CHECK(!out_tail[0].tail.empty());
    CHECK((out_tail[0].bary - b_hi).norm() < 1e-14);

    // Case 2 (without tail): plain double barycentric sum rounds outside tet 492 by <= 0.5 ulp
    // (> 1e-9 * tet_size), so plain locate() returns -1 while the true rounding box intersects
    // tet 492.
    TetPoint tp_plain;
    tp_plain.tet = 0;
    tp_plain.bary = b_hi;
    Eigen::Vector3d pos_plain = Eigen::Vector3d::Zero();
    for (int k = 0; k < 4; ++k) pos_plain += tp_plain.bary[k] * P[size_t(k)];
    // Locate directly via rounding-bound fallback on both pos_rounded (from mpq_get_d) and a
    // plain-double position outside by > 1e-9 * tet_size.
    const auto [tu_r, bu_r] = loc.locate_within_ulp(pos_rounded, 0);
    CHECK(tu_r == 0);
    CHECK(bu_r.minCoeff() >= 0.0);
    CHECK(std::abs(bu_r.sum() - 1.0) < 1e-14);
    const auto out_plain = vt.to_output({tp_plain});
    REQUIRE(out_plain.size() == 1);
    CHECK(out_plain[0].tet == 0);

    // Case 3: a point shifted 2 ULPs outward from pos_rounded must still be rejected (-1).
    Eigen::Vector3d far = pos_rounded;
    far[1] = std::nextafter(std::nextafter(pos_rounded[1], -1e300), -1e300);
    CHECK(loc.locate(far, 0).first < 0);
    CHECK(loc.locate_within_ulp(far, 0).first < 0);
    (void)pos_plain;
}

TEST_CASE("volume-map-app-locates-small-tet-375264", "[volume_map]")
{
    // Regression test for volume_app.cpp sampling report on a small tet (from Thingi10K 375264
    // tet 492, shifted by a small smooth edit): TetLocator::locate() uses a 1e-9 * tet_size
    // tolerance smaller than the coordinate rounding error, so locating mapped VolumePoints using
    // only rounded .position undercounts both `located` and `regions_kept`.
    using history::SurfaceHistory;
    using history::VolumeEdit;
    using history::VolumeHistory;
    using history::VolumeOp;

    const std::vector<Eigen::Vector3d> P0 = {
        {0x1.41fd881f1524bp+5, 0x1.1179b4220f71ap+6, 0x1.87a73b26bafd8p+1},
        {0x1.41fd881f1524p+5, 0x1.1179b42df8283p+6, 0x1.87a734282936ap+1},
        {0x1.41fd881f1526ep+5, 0x1.1179b42df8291p+6, 0x1.87a7342829513p+1},
        {0x1.41fd881f1526ep+5, 0x1.1179b42df827fp+6, 0x1.87a7342829513p+1},
    };
    // Keep vertex 0 moving outward slightly along (P0[0] - P0[1]) so the tet stays positive.
    std::vector<Eigen::Vector3d> P1 = P0;
    P1[0] = P0[0] + 0.1 * (P0[0] - P0[1]);

    auto make_mesh = [](const std::vector<Eigen::Vector3d>& P) {
        MeshData m;
        m.V.resize(4, 3);
        for (int i = 0; i < 4; ++i) m.V.row(i) = P[size_t(i)].transpose();
        CellData block;
        block.connectivity.resize(1, 4);
        for (int k = 0; k < 4; ++k) block.connectivity(0, k) = k;
        DataMatrix<uint8_t> tags(1, 1);
        tags(0, 0) = 1;
        block.attributes["tags"] = {tags, {"mat0"}};
        m.cells[CellType::Tetrahedron] = std::move(block);
        return m;
    };

    SurfaceHistory sh;
    sh.vertices = P0;
    sh.vertex_alive.assign(4, 1);
    constexpr int kF[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    for (int f = 0; f < 4; ++f) {
        std::array<uint64_t, 3> g = {{uint64_t(kF[f][0]), uint64_t(kF[f][1]), uint64_t(kF[f][2])}};
        if (volume::orient(P0[g[0]], P0[g[1]], P0[g[2]], P0[size_t(f)]) > 0) std::swap(g[1], g[2]);
        sh.faces.push_back(g);
    }
    sh.face_alive.assign(4, 1);
    history::Edit se;
    se.kind = history::EditKind::move_vertices;
    se.moves.push_back({0, P1[0]});
    sh.edits.push_back(se);

    VolumeHistory vh;
    vh.regions = {{0}};
    vh.tag_names[0] = "mat0";
    vh.surface = surface_key(sh);
    VolumeEdit ve;
    ve.op = VolumeOp::smooth;
    ve.first_edit = 0;
    ve.n_edits = 1;
    ve.vertices = {0, 1, 2, 3};
    ve.positions = P0;
    ve.surface_before = {0, 1, 2, 3};
    ve.surface_after = {0, 1, 2, 3};
    ve.moved = {{0, P1[0]}};
    ve.tets = {{{0, 1, 2, 3}}};
    ve.regions = {0};
    ve.op_vertices = {0};
    vh.edits.push_back(ve);

    const MeshMap meshes{{"start", make_mesh(P0)}, {"end", make_mesh(P1)}};
    nlohmann::json j = {
        {"history", nlohmann::json::binary(sh.to_bytes())},
        {"volume_history", nlohmann::json::binary(vh.to_bytes())},
        {"operation", "volume"},
        {"tet_mesh", "start"},
        {"output_tet_mesh", "end"},
        {"samples", 200},
        {"source_accuracy", std::ldexp(1.0, -60)}};
    const auto [outputs, report] = components::tracking::tracking(j, meshes);
    CHECK(outputs.empty());
    REQUIRE(report.at("stats").at("built") == 1);
    REQUIRE(report.at("stats").at("failed") == 0);
    INFO(
        "located=" << report.at("located") << " regions_kept=" << report.at("regions_kept")
                   << " moved=" << report.at("moved")
                   << " tailed=" << report.at("stats").at("tailed"));
    CHECK(report.at("located") == 200);
    CHECK(report.at("regions_kept") == 200);

    // Also exercise the plain-double (no tail) fallback path via locate_within_ulp.
    j["certify"] = false;
    const auto [outputs_plain, report_plain] = components::tracking::tracking(j, meshes);
    CHECK(outputs_plain.empty());
    REQUIRE(report_plain.at("stats").at("tailed") == 0);
    CHECK(report_plain.at("located") == 200);
    CHECK(report_plain.at("regions_kept") == 200);
}

TEST_CASE("volume-tracking-exact-input-on-rounding-outside-tet-91658", "[volume_map]")
{
    // Regression test from Thingi10K 91658 refine (tet 7980): a valid TetPoint very close to a
    // slanted outer face (bary[1] = 5.3e-16) can have its double-accumulated position (or
    // rounded position + tail) land slightly outside its own tet, causing VolumeMap to see an
    // out-of-mesh point and fail to move or fail certification. VolumeTracking::map_points()
    // checks exact containment in the point's own tet and passes VolumePoint::exact when
    // rounding pushed it outside, and uses there[i].exact on the output side when locate() hits.
    using history::SurfaceHistory;
    using history::VolumeEdit;
    using history::VolumeHistory;
    using history::VolumeOp;
    using Q = wmtk::Rational;

    const std::vector<Eigen::Vector3d> P0 = {
        {-0x1.f0cea361cf61cp+2, 0x1.a104822c7f052p+4, 0x1.417bb7c7eebf7p+0},
        {-0x1.7154ad715d91ep+2, 0x1.a8104da8c1a3cp+4, 0x0p+0},
        {-0x1.20202df7ec43bp+3, 0x1.9b795acd14dd2p+4, 0x0p+0},
        {-0x1.cf2e9df81673bp+2, 0x1.b9c65216b3158p+4, 0x0p+0},
    };
    // Shrink v0 slightly toward v1 so P1 is strictly inside P0 and the slanted face (v0,v2,v3)
    // moves inward; an unmoved point just outside (v0,v2,v3) of P0 stays outside P1 too.
    std::vector<Eigen::Vector3d> P1 = P0;
    P1[0] = P0[0] + 0.1 * (P0[1] - P0[0]);
    REQUIRE(volume::orient(P0[0], P0[1], P0[2], P0[3]) > 0);
    REQUIRE(volume::orient(P1[0], P1[1], P1[2], P1[3]) > 0);

    auto make_mesh = [](const std::vector<Eigen::Vector3d>& P) {
        MeshData m;
        m.V.resize(4, 3);
        for (int i = 0; i < 4; ++i) m.V.row(i) = P[size_t(i)].transpose();
        CellData block;
        block.connectivity.resize(1, 4);
        for (int k = 0; k < 4; ++k) block.connectivity(0, k) = k;
        DataMatrix<uint8_t> tags(1, 1);
        tags(0, 0) = 1;
        block.attributes["tags"] = {tags, {"mat0"}};
        m.cells[CellType::Tetrahedron] = std::move(block);
        return m;
    };

    SurfaceHistory sh;
    sh.vertices = P0;
    sh.vertex_alive.assign(4, 1);
    constexpr int kF[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    for (int f = 0; f < 4; ++f) {
        std::array<uint64_t, 3> g = {{uint64_t(kF[f][0]), uint64_t(kF[f][1]), uint64_t(kF[f][2])}};
        if (volume::orient(P0[g[0]], P0[g[1]], P0[g[2]], P0[size_t(f)]) > 0) std::swap(g[1], g[2]);
        sh.faces.push_back(g);
    }
    sh.face_alive.assign(4, 1);
    history::Edit se;
    se.kind = history::EditKind::move_vertices;
    se.moves.push_back({0, P1[0]});
    sh.edits.push_back(se);

    VolumeHistory vh;
    vh.regions = {{0}};
    vh.tag_names[0] = "mat0";
    vh.surface = surface_key(sh);
    VolumeEdit ve;
    ve.op = VolumeOp::smooth;
    ve.first_edit = 0;
    ve.n_edits = 1;
    ve.vertices = {0, 1, 2, 3};
    ve.positions = P0;
    ve.surface_before = {0, 1, 2, 3};
    ve.surface_after = {0, 1, 2, 3};
    ve.moved = {{0, P1[0]}};
    ve.tets = {{{0, 1, 2, 3}}};
    ve.regions = {0};
    ve.op_vertices = {0};
    vh.edits.push_back(ve);

    VolumeTracking vt(sh, vh, make_mesh(P0), make_mesh(P1));
    auto exact_pos_of = [&](const TetPoint& tp) -> volume::QPoint {
        volume::QPoint xq = {{Q(0.), Q(0.), Q(0.)}};
        Q sum(0.);
        for (int k = 0; k < 4; ++k) {
            Q bk(tp.bary[k]);
            for (const auto& tl : tp.tail) bk = bk + Q(tl[k]);
            sum = sum + bk;
            for (int d = 0; d < 3; ++d) xq[d] = xq[d] + bk * Q(P0[size_t(k)][d]);
        }
        for (int d = 0; d < 3; ++d) xq[d] = xq[d] / sum;
        return xq;
    };
    auto check_matches_exact_map = [&](const TetPoint& tp) {
        VolumePoint vp;
        vp.exact = std::make_shared<volume::QPoint>(exact_pos_of(tp));
        vp.position = volume::to_d(*vp.exact);
        vp.region = 0;
        const auto ref = vt.map().to_output({vp});
        REQUIRE(ref.size() == 1);
        const auto out = vt.to_output({tp});
        REQUIRE(out.size() == 1);
        REQUIRE(out[0].tet == 0);
        Eigen::Vector3d out_pos = Eigen::Vector3d::Zero();
        for (int k = 0; k < 4; ++k) out_pos += out[0].bary[k] * P1[size_t(k)];
        CHECK((out_pos - ref[0].position).norm() < 1e-13);
        const auto back = vt.to_input(out);
        REQUIRE(back[0].tet == 0);
        CHECK((back[0].bary - tp.bary).norm() < 1e-14);
        return ref[0];
    };

    // Case 1 (empty tail): double-accumulated bary * V lands outside tet 7980.
    TetPoint tp_plain;
    tp_plain.tet = 0;
    tp_plain.bary = Eigen::Vector4d(
        0x1.999999999999ap-3,
        0x1.318631e32a80dp-51,
        0x1.3333333333333p-2,
        0x1.ffffffffffff7p-2);
    Eigen::Vector3d x_double = Eigen::Vector3d::Zero();
    for (int k = 0; k < 4; ++k) x_double += tp_plain.bary[k] * P0[size_t(k)];
    REQUIRE_FALSE(volume::inside(x_double, P0[0], P0[1], P0[2], P0[3]));
    check_matches_exact_map(tp_plain);

    // Case 2 (non-empty tail): 106-bit position + tail[0] still rounds outside tet 7980.
    TetPoint tp_tail;
    tp_tail.tet = 0;
    tp_tail.bary = Eigen::Vector4d(0.1, 0.0, 0.3, 0.6);
    tp_tail.lo = Eigen::Vector4d(0.0, 1e-35, 0.0, -1e-35);
    tp_tail.tail = {tp_tail.lo};
    check_matches_exact_map(tp_tail);

    // Case 3 (on a slanted outer face where VolumeMap keeps there[i].exact while locate() hits):
    bool hit_exact_output = false;
    for (int zero_k : {1, 2, 3}) {
        TetPoint tp_face;
        tp_face.tet = 0;
        tp_face.bary = Eigen::Vector4d(0.2, 0.3, 0.3, 0.2);
        tp_face.bary[zero_k] = 0.0;
        tp_face.bary /= tp_face.bary.sum();
        const auto ref_face = check_matches_exact_map(tp_face);
        if (ref_face.exact != nullptr) {
            hit_exact_output = true;
            break;
        }
    }
    REQUIRE(hit_exact_output);

    CHECK(vt.map().stats().uncertified == 0);
}

TEST_CASE("volume-tracking-nonpositive-tet-keeps-double-fallback", "[volume_map]")
{
    // Regression test for tracking-example-simwild-volume: when an unrounded vertex causes a tet
    // in the double .msh file to be inverted (volume::orient <= 0) across a region interface
    // while the exact history tet is positive, a barycentric point of that inverted file tet can
    // have its exact combination xq land on the other region's side. Passing VolumePoint::exact
    // would disable VolumeMap's locate_at_doubles() fallback and skip the exact-position edit,
    // failing certification. VolumeTracking::map_points() must only set VolumePoint::exact when
    // the file tet has strictly positive exact volume (volume::orient > 0).
    using history::SurfaceHistory;
    using history::VolumeEdit;
    using history::VolumeHistory;
    using history::VolumeOp;
    using Q = wmtk::Rational;

    // Interface plane x + y + z = 1: v0=(1,0,0), v1=(0,1,0), v2=(0,0,1).
    // v3=(0,0,0) is region 0 (x+y+z < 1); v4=(1,1,1) is region 1 (x+y+z > 1).
    // v5_double=(1/3,1/3,1/3) has sum 1 - 1.11e-16 < 1, inverting tet (0,1,2,5) in doubles,
    // whereas v5_exact=(1/3,1/3,1/3 + 1e-15) has sum > 1 so all 5 tets are positive exactly.
    const std::vector<Eigen::Vector3d> P0 = {
        {1.0, 0.0, 0.0}, // 0
        {0.0, 1.0, 0.0}, // 1
        {0.0, 0.0, 1.0}, // 2
        {0.0, 0.0, 0.0}, // 3 (region 0 apex)
        {1.0, 1.0, 1.0}, // 4 (region 1 apex)
        {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}, // 5 (unrounded in exact history)
    };
    const history::ExactPoint v5_exact = {{Q(1) / Q(3), Q(1) / Q(3), Q(1) / Q(3) + Q(1e-15)}};
    const Eigen::Vector3d v0_moved(0.8, 0.0, 0.0);
    const Eigen::Vector3d v5_moved(0.45, 0.45, 0.45);
    std::vector<Eigen::Vector3d> P1 = P0;
    P1[0] = v0_moved;
    std::vector<Eigen::Vector3d> P2 = P1;
    P2[5] = v5_moved;

    // Tets (positively oriented in exact geometry):
    //   0: (0, 2, 1, 3) region 0
    //   1: (0, 1, 2, 5) region 1  (inverted in P0 doubles!)
    //   2: (0, 1, 5, 4) region 1
    //   3: (1, 2, 5, 4) region 1
    //   4: (2, 0, 5, 4) region 1
    const std::vector<std::array<uint32_t, 4>> T = {
        {{0, 2, 1, 3}},
        {{0, 1, 2, 5}},
        {{0, 1, 5, 4}},
        {{1, 2, 5, 4}},
        {{2, 0, 5, 4}},
    };
    const std::vector<uint32_t> R = {0, 1, 1, 1, 1};
    REQUIRE(volume::orient(P0[0], P0[1], P0[2], P0[5]) < 0);
    REQUIRE(volume::orient(P2[0], P2[1], P2[2], P2[5]) > 0);

    auto make_mesh = [&](const std::vector<Eigen::Vector3d>& P) {
        MeshData m;
        m.V.resize(Eigen::Index(P.size()), 3);
        for (size_t i = 0; i < P.size(); ++i) m.V.row(Eigen::Index(i)) = P[i].transpose();
        CellData block;
        block.connectivity.resize(Eigen::Index(T.size()), 4);
        DataMatrix<uint8_t> tags(Eigen::Index(T.size()), 2);
        tags.setZero();
        for (size_t i = 0; i < T.size(); ++i) {
            for (int k = 0; k < 4; ++k) block.connectivity(Eigen::Index(i), k) = T[i][size_t(k)];
            tags(Eigen::Index(i), Eigen::Index(R[i])) = 1;
        }
        block.attributes["tags"] = {tags, {"mat0", "mat1"}};
        m.cells[CellType::Tetrahedron] = std::move(block);
        return m;
    };

    // Track interface face (0, 1, 2) + outer faces of the 2-region prism.
    SurfaceHistory sh;
    sh.vertices = P0;
    sh.vertex_alive.assign(P0.size(), 1);
    sh.faces = {
        {{0, 1, 2}},
        {{0, 2, 3}},
        {{2, 1, 3}},
        {{1, 0, 3}},
        {{0, 1, 4}},
        {{1, 2, 4}},
        {{2, 0, 4}},
    };
    sh.face_alive.assign(sh.faces.size(), 1);
    history::Edit se0;
    se0.kind = history::EditKind::move_vertices;
    se0.moves.push_back({0, v0_moved});
    sh.edits.push_back(se0);
    history::Edit se1;
    se1.kind = history::EditKind::move_vertices;
    se1.moves.push_back({5, v5_moved});
    sh.edits.push_back(se1);

    VolumeHistory vh;
    vh.regions = {{0}, {1}};
    vh.tag_names[0] = "mat0";
    vh.tag_names[1] = "mat1";
    vh.surface = surface_key(sh);
    // VolumeEdit 0: smooth v0 -> v0_moved while v5 is still at exact v5_exact (shifts the
    // interface downward across xq, so an edit-0 skip lands xq deep inside region 1 for edit 1!).
    {
        VolumeEdit ve;
        ve.op = VolumeOp::smooth;
        ve.first_edit = 0;
        ve.n_edits = 1;
        ve.vertices = {0, 1, 2, 3, 4, 5};
        ve.positions = P0;
        ve.exact[5] = v5_exact;
        ve.surface_before = {0, 1, 2, 3, 4, 5};
        ve.surface_after = {0, 1, 2, 3, 4, 5};
        ve.moved = {{0, v0_moved}};
        ve.tets = T;
        ve.regions = R;
        ve.op_vertices = {0};
        vh.edits.push_back(ve);
    }
    // VolumeEdit 1: smooth v5 from v5_exact -> v5_moved in region 1.
    {
        VolumeEdit ve;
        ve.op = VolumeOp::smooth;
        ve.first_edit = 1;
        ve.n_edits = 1;
        ve.vertices = {0, 1, 2, 4, 5};
        ve.positions = {P1[0], P1[1], P1[2], P1[4], P1[5]};
        ve.exact[4] = v5_exact;
        ve.surface_before = {0, 1, 2, 4, 5};
        ve.surface_after = {0, 1, 2, 4, 5};
        ve.moved = {{4, v5_moved}};
        ve.tets = {{{0, 1, 2, 4}}, {{0, 1, 4, 3}}, {{1, 2, 4, 3}}, {{2, 0, 4, 3}}};
        ve.regions = {1, 1, 1, 1};
        ve.op_vertices = {4};
        vh.edits.push_back(ve);
    }

    VolumeTracking vt(sh, vh, make_mesh(P0), make_mesh(P2));
    // Tet 1 = (0, 1, 2, 5) is inverted in P0 doubles; with bary = (0.3, 0.3, 0.0, 0.4),
    // double x rounds slightly outside tet 1 (sum(x) > 1, inside positive region-1 tets),
    // while exact xq has sum(xq) < 1 (on the region-0 side).
    TetPoint tp;
    tp.tet = 1;
    tp.bary = Eigen::Vector4d(0.3, 0.3, 0.0, 0.4);
    Eigen::Vector3d x_d = Eigen::Vector3d::Zero();
    for (int k = 0; k < 4; ++k) x_d += tp.bary[k] * P0[T[1][size_t(k)]];
    REQUIRE_FALSE(volume::inside(x_d, P0[0], P0[1], P0[2], P0[5]));

    const auto out = vt.to_output({tp});
    REQUIRE(out.size() == 1);
    REQUIRE(out[0].tet != kNoId);
    const auto back = vt.to_input(out);
    REQUIRE(back.size() == 1);
    REQUIRE(back[0].tet != kNoId);
    Eigen::Vector3d back_x = Eigen::Vector3d::Zero();
    for (int k = 0; k < 4; ++k) back_x += back[0].bary[k] * P0[T[back[0].tet][size_t(k)]];
    CHECK(vt.map().stats().uncertified == 0);
    CHECK((back_x - x_d).norm() < 1e-12);
}

TEST_CASE("volume-tracking-certifies-output-tetpoint-barycentric-rounding", "[volume_map]")
{
    // Regression test for Thingi10K #97939: VolumeMap::to_output() can return a plain double
    // position (tail.empty()) that round-trips cleanly as a VolumePoint, yet storing it as 4
    // double barycentric weights in a TetPoint shifts the reconstructed double position by a few
    // 1e-17 * diag; near an ultra-thin tet that tiny shift maps back with O(1e-3..1e-1) error and
    // zero warnings. VolumeTracking::map_points() must certify the read-back VolumePoint with
    // VolumeMap's own return criterion and add exact barycentric tail terms whenever needed,
    // across all three locate branches (locate hit, locate_exact, locate_within_ulp).
    using history::SurfaceHistory;
    using history::VolumeEdit;
    using history::VolumeHistory;
    using history::VolumeOp;

    auto make_tet_mesh = [](const std::vector<Eigen::Vector3d>& P) {
        MeshData m;
        m.V.resize(4, 3);
        for (int i = 0; i < 4; ++i) m.V.row(i) = P[size_t(i)].transpose();
        CellData block;
        block.connectivity.resize(1, 4);
        for (int k = 0; k < 4; ++k) block.connectivity(0, k) = k;
        DataMatrix<uint8_t> tags(1, 1);
        tags(0, 0) = 1;
        block.attributes["tags"] = {tags, {"mat0"}};
        m.cells[CellType::Tetrahedron] = std::move(block);
        return m;
    };
    auto build_one_tet_tracking = [&](const std::vector<Eigen::Vector3d>& P0,
                                      const std::vector<Eigen::Vector3d>& P1,
                                      const uint32_t moved_v) {
        REQUIRE(volume::orient(P0[0], P0[1], P0[2], P0[3]) > 0);
        REQUIRE(volume::orient(P1[0], P1[1], P1[2], P1[3]) > 0);
        SurfaceHistory sh;
        sh.vertices = P0;
        sh.vertex_alive.assign(4, 1);
        constexpr int kF[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
        for (int f = 0; f < 4; ++f) {
            std::array<uint64_t, 3> g = {
                {uint64_t(kF[f][0]), uint64_t(kF[f][1]), uint64_t(kF[f][2])}};
            if (volume::orient(P0[g[0]], P0[g[1]], P0[g[2]], P0[size_t(f)]) > 0) {
                std::swap(g[1], g[2]);
            }
            sh.faces.push_back(g);
        }
        sh.face_alive.assign(4, 1);
        history::Edit se;
        se.kind = history::EditKind::move_vertices;
        se.moves.push_back({moved_v, P1[moved_v]});
        sh.edits.push_back(se);

        VolumeHistory vh;
        vh.regions = {{0}};
        vh.tag_names[0] = "mat0";
        vh.surface = surface_key(sh);
        VolumeEdit ve;
        ve.op = VolumeOp::smooth;
        ve.first_edit = 0;
        ve.n_edits = 1;
        ve.vertices = {0, 1, 2, 3};
        ve.positions = P0;
        ve.surface_before = {0, 1, 2, 3};
        ve.surface_after = {0, 1, 2, 3};
        ve.moved = {{moved_v, P1[moved_v]}};
        ve.tets = {{{0, 1, 2, 3}}};
        ve.regions = {0};
        ve.op_vertices = {moved_v};
        vh.edits.push_back(ve);

        return VolumeTracking(sh, vh, make_tet_mesh(P0), make_tet_mesh(P1));
    };

    // --- Branch 1: TetLocator::locate() hit ---
    // Exact dyadic vertices on base plane 3/8 * x + 5/8 * y + z = 0; v3 compresses from z = 1
    // down to z = 2^-42. Take p_out = (0, 0, (1/23)*h) inside P1 and its exact preimage p_in in
    // P0: VolumeMap::to_output(p_in) returns plain double p_out (tail.empty() == true), yet
    // double barycentric reconstruction in P1 shifts 3/8 * x + 5/8 * y + z by ~2.78e-17, which
    // maps back with ~1.2e-4 error and zero warnings unless a barycentric tail is added.
    {
        const double h = std::ldexp(1.0, -42);
        const std::vector<Eigen::Vector3d> P0 = {
            {1.0, 0.0, -0.375},
            {-0.5, 1.0, -0.4375},
            {-0.5, -1.0, 0.8125},
            {0.0, 0.0, 1.0},
        };
        std::vector<Eigen::Vector3d> P1 = P0;
        P1[3] = Eigen::Vector3d(0.0, 0.0, h);
        VolumeTracking vt = build_one_tet_tracking(P0, P1, 3);

        // Start from p_out = (0, 0, (12/23) * h) in P1 (above the star centre so the moving
        // sub-tets stretch z by ~2^42) and pull back to p_in in P0.
        VolumePoint vp_target;
        vp_target.position = Eigen::Vector3d(0.0, 0.0, (12.0 / 23.0) * h);
        vp_target.region = 0;
        const auto vp_pre = vt.map().to_input({vp_target});
        REQUIRE(vp_pre.size() == 1);
        const Eigen::Vector3d p_in = vp_pre[0].position;

        TetLocator loc0(std::make_shared<const TetMeshData>(vt.input_mesh()));
        const auto [t0, b0] = loc0.locate(p_in, 0);
        REQUIRE(t0 == 0);
        TetPoint tp;
        tp.tet = 0;
        tp.bary = b0;
        Eigen::Vector3d p_in_tet = Eigen::Vector3d::Zero();
        for (int k = 0; k < 4; ++k) p_in_tet += tp.bary[k] * P0[size_t(k)];

        // Confirm VolumeMap itself returns an untailed double position and locate() hits.
        VolumePoint vp_in;
        vp_in.position = p_in_tet;
        vp_in.region = 0;
        const auto vp_out = vt.map().to_output({vp_in});
        REQUIRE(vp_out.size() == 1);
        REQUIRE(vp_out[0].tail.empty());
        TetLocator loc(std::make_shared<const TetMeshData>(vt.output_mesh()));
        const auto [t_hit, b_hit] = loc.locate(vp_out[0].position, 0);
        REQUIRE(t_hit == 0);
        Eigen::Vector3d recon_plain = Eigen::Vector3d::Zero();
        for (int k = 0; k < 4; ++k) recon_plain += b_hit[k] * P1[size_t(k)];
        VolumePoint vp_plain;
        vp_plain.position = recon_plain;
        vp_plain.region = 0;
        const auto vp_plain_back = vt.map().to_input({vp_plain});
        // Without output certification, plain 4-double barycentric storage drifts by > 1e-5!
        REQUIRE((vp_plain_back[0].position - p_in_tet).norm() > 1e-5);

        const auto out = vt.to_output({tp});
        REQUIRE(out.size() == 1);
        REQUIRE(out[0].tet == 0);
        CHECK_FALSE(out[0].tail.empty());
        const auto back = vt.to_input(out);
        REQUIRE(back.size() == 1);
        REQUIRE(back[0].tet == 0);
        Eigen::Vector3d p_back = Eigen::Vector3d::Zero();
        for (int k = 0; k < 4; ++k) p_back += back[0].bary[k] * P0[size_t(k)];
        CHECK(vt.map().stats().uncertified == 0);
        CHECK((p_back - p_in_tet).norm() < 1e-14);
    }

    // --- Branches 2 & 3: small tet at large coordinates where locate() misses ---
    // At offset 68, 0.5 ULP is ~7.1e-15 while 1e-9 * (1e-8) = 1e-17, so locate() misses points
    // within 0.5 ULP of the boundary and falls through to locate_exact() (when tailed) or
    // locate_within_ulp() (when plain double). Verify both branches certify output TetPoints.
    {
        const double off = 68.0;
        const double s = 1e-8;
        const double h_out = 1e-21;
        const std::vector<Eigen::Vector3d> P0 = {
            {off + s, off, off - 0.3 * s},
            {off, off + s, off},
            {off - 0.7 * s, off, off + 0.21 * s},
            {off, off, off + s},
        };
        std::vector<Eigen::Vector3d> P1 = P0;
        P1[3] = Eigen::Vector3d(off, off, off + h_out);
        // If off + h_out rounds to off in double, keep P1[3] strictly positive by using 1 ULP.
        const double eps_z = std::nextafter(off, off + 1.0) - off; // ~1.42e-14
        P1[3] = Eigen::Vector3d(off, off, off + eps_z);
        VolumeTracking vt = build_one_tet_tracking(P0, P1, 3);
        TetLocator loc(std::make_shared<const TetMeshData>(vt.output_mesh()));

        // Branch 2 (locate_exact): interior point compressed by ~s / eps_z ~ 7e5 -> VolumeMap
        // emits a tailed VolumePoint; locate_exact() recovers it when locate() misses and
        // certification ensures accurate TetPoint round-trip to within 2^-50 * 68 (~6e-14).
        TetPoint tp_ex;
        tp_ex.tet = 0;
        tp_ex.bary = Eigen::Vector4d(0.2, 0.3, 0.3, 0.2);
        Eigen::Vector3d p_ex_in = Eigen::Vector3d::Zero();
        for (int k = 0; k < 4; ++k) p_ex_in += tp_ex.bary[k] * P0[size_t(k)];
        const auto out_ex = vt.to_output({tp_ex});
        REQUIRE(out_ex.size() == 1);
        REQUIRE(out_ex[0].tet == 0);
        const auto back_ex = vt.to_input(out_ex);
        REQUIRE(back_ex.size() == 1);
        REQUIRE(back_ex[0].tet == 0);
        Eigen::Vector3d p_ex_back = Eigen::Vector3d::Zero();
        for (int k = 0; k < 4; ++k) p_ex_back += back_ex[0].bary[k] * P0[size_t(k)];
        CHECK((p_ex_back - p_ex_in).norm() < 1e-13);

        // Branch 3 (locate_within_ulp): exact rational point on the base face (P1[0], P1[1],
        // P1[2]) truncated to double via volume::to_d() falls within 1 ULP outside P1 so
        // locate() returns -1 while locate_within_ulp() finds tet 0 and returns exact
        // non-negative barycentric weights summing to 1.
        using Q = wmtk::Rational;
        const std::array<Q, 3> wf = {{Q(1) / Q(3), Q(1) / Q(3), Q(1) / Q(3)}};
        volume::QPoint q_face = {{Q(0.), Q(0.), Q(0.)}};
        for (int k = 0; k < 3; ++k) {
            const auto vk = volume::to_q(P1[size_t(k)]);
            for (int d = 0; d < 3; ++d) q_face[d] = q_face[d] + wf[size_t(k)] * vk[d];
        }
        const Eigen::Vector3d p_ulp_out = volume::to_d(q_face);
        REQUIRE(loc.locate(p_ulp_out, 0).first < 0);
        std::array<wmtk::Rational, 4> lu;
        const auto [tu, bu] = loc.locate_within_ulp(p_ulp_out, 0, &lu);
        REQUIRE(tu == 0);
        wmtk::Rational sum(0.);
        for (int k = 0; k < 4; ++k) {
            CHECK(lu[size_t(k)].get_sign() >= 0);
            sum = sum + lu[size_t(k)];
        }
        CHECK(sum == wmtk::Rational(1.));
        CHECK(bu.allFinite());
        CHECK(vt.map().stats().uncertified == 0);
        CHECK(vt.map().stats().tet_uncertified == 0);
    }
}

TEST_CASE("volume-tracking-counts-uncertified-tetpoint-at-tail-limit", "[volume_map]")
{
    // When VolumeTracking::map_points() exhausts the allowed barycentric tail terms and the
    // read-back VolumePoint still fails certify_images(), the unresolved output TetPoint must be
    // counted in VolumeMapStats::tet_uncertified and reported in stats_report() rather than
    // silently accepted.
    using history::SurfaceHistory;
    using history::VolumeEdit;
    using history::VolumeHistory;
    using history::VolumeOp;

    struct TailCapGuard
    {
        int prev;
        explicit TailCapGuard(const int v)
            : prev(wmtk::components::tracking::detail::max_tet_tail_terms_override())
        {
            wmtk::components::tracking::detail::max_tet_tail_terms_override() = v;
        }
        ~TailCapGuard()
        {
            wmtk::components::tracking::detail::max_tet_tail_terms_override() = prev;
        }
    };

    const double h = std::ldexp(1.0, -42);
    const std::vector<Eigen::Vector3d> P0 = {
        {1.0, 0.0, -0.375},
        {-0.5, 1.0, -0.4375},
        {-0.5, -1.0, 0.8125},
        {0.0, 0.0, 1.0},
    };
    std::vector<Eigen::Vector3d> P1 = P0;
    P1[3] = Eigen::Vector3d(0.0, 0.0, h);

    auto make_tet_mesh = [](const std::vector<Eigen::Vector3d>& P) {
        MeshData m;
        m.V.resize(4, 3);
        for (int i = 0; i < 4; ++i) m.V.row(i) = P[size_t(i)].transpose();
        CellData block;
        block.connectivity.resize(1, 4);
        for (int k = 0; k < 4; ++k) block.connectivity(0, k) = k;
        DataMatrix<uint8_t> tags(1, 1);
        tags(0, 0) = 1;
        block.attributes["tags"] = {tags, {"mat0"}};
        m.cells[CellType::Tetrahedron] = std::move(block);
        return m;
    };

    SurfaceHistory sh;
    sh.vertices = P0;
    sh.vertex_alive.assign(4, 1);
    constexpr int kF[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    for (int f = 0; f < 4; ++f) {
        std::array<uint64_t, 3> g = {{uint64_t(kF[f][0]), uint64_t(kF[f][1]), uint64_t(kF[f][2])}};
        if (volume::orient(P0[g[0]], P0[g[1]], P0[g[2]], P0[size_t(f)]) > 0) {
            std::swap(g[1], g[2]);
        }
        sh.faces.push_back(g);
    }
    sh.face_alive.assign(4, 1);
    history::Edit se;
    se.kind = history::EditKind::move_vertices;
    se.moves.push_back({3, P1[3]});
    sh.edits.push_back(se);

    VolumeHistory vh;
    vh.regions = {{0}};
    vh.tag_names[0] = "mat0";
    vh.surface = surface_key(sh);
    VolumeEdit ve;
    ve.op = VolumeOp::smooth;
    ve.first_edit = 0;
    ve.n_edits = 1;
    ve.vertices = {0, 1, 2, 3};
    ve.positions = P0;
    ve.surface_before = {0, 1, 2, 3};
    ve.surface_after = {0, 1, 2, 3};
    ve.moved = {{3, P1[3]}};
    ve.tets = {{{0, 1, 2, 3}}};
    ve.regions = {0};
    ve.op_vertices = {3};
    vh.edits.push_back(ve);

    VolumeTracking vt(sh, vh, make_tet_mesh(P0), make_tet_mesh(P1));
    VolumePoint vp_target;
    vp_target.position = Eigen::Vector3d(0.0, 0.0, (12.0 / 23.0) * h);
    vp_target.region = 0;
    const auto vp_pre = vt.map().to_input({vp_target});
    REQUIRE(vp_pre.size() == 1);
    TetLocator loc0(std::make_shared<const TetMeshData>(vt.input_mesh()));
    const auto [t0, b0] = loc0.locate(vp_pre[0].position, 0);
    REQUIRE(t0 == 0);
    TetPoint tp;
    tp.tet = 0;
    tp.bary = b0;

    // Capping barycentric tail terms to 0 prevents escalation on a point that requires a tail:
    // VolumeMap::map() still certifies the VolumePoint (uncertified == 0), while TetPoint output
    // certification records tet_uncertified == 1.
    {
        TailCapGuard guard(0);
        const auto out_capped = vt.to_output({tp});
        REQUIRE(out_capped.size() == 1);
        REQUIRE(out_capped[0].tet == 0);
        CHECK(out_capped[0].tail.empty());
        CHECK(vt.map().stats().uncertified == 0);
        CHECK(vt.map().stats().tet_uncertified == 1);
        CHECK(stats_report(vt.map().stats())["tet_uncertified"] == 1);
    }

    // With the default limit restored, mapping the same point adds a tail and does not increment
    // tet_uncertified.
    const auto out_ok = vt.to_output({tp});
    REQUIRE(out_ok.size() == 1);
    CHECK_FALSE(out_ok[0].tail.empty());
    CHECK(vt.map().stats().uncertified == 0);
    CHECK(vt.map().stats().tet_uncertified == 1);
}

TEST_CASE("volume-map-rejects-real-patch-with-winding-two-267666", "[volume_map]")
{
    // Regression test from Thingi10K #267666 (refine, op 17051, collapse v1 -> v7):
    // The 15-tet -> 11-tet collapse has 3 chords, so VolumeMap decomposes it via
    // decompose_collapse() + virtual_states() / lp_place(). In the resulting virtual state p2,
    // virtual vertex v14 sits ~4.78e-15 from v7 and all 7 tets of the refined-a post-collapse
    // patch have strictly positive volume and pass StarPatch::make() + place_centre(), yet the
    // patch self-overlaps with boundary_winding() == 2. Without checking boundary_winding() == 1
    // in try_real_patch(), embed() accepts this patch and to_input() fails with
    // "radial: an image out of its patch" (through_failed > 0, uncertified > 0).
    using namespace volume;
    using history::Edit;
    using history::EditKind;
    using history::SurfaceHistory;
    using history::VolumeEdit;
    using history::VolumeHistory;
    using history::VolumeOp;

    // Part 1: exact 7-tet refined-a post-collapse patch from #267666 op 17051.
    {
        Positions P7(16, Eigen::Vector3d::Zero());
        P7[0] = {-0x1.b33597541d5cp+2, -0x1.378805a417314p+2, 0x1.d4baed4a96c6ep+1};
        P7[6] = {-0x1.58ad667d8016bp+2, -0x1.5bac713e91554p+2, 0x1.403ebf229f8e9p+1};
        P7[7] = {-0x1.2f7f54dbc60eep+2, -0x1.1b0a841d710d7p+2, 0x1.3fc622258983ep+1};
        P7[8] = {-0x1.7d7d372c40472p+1, -0x1.03d93a4b731d2p+2, 0x1.4647ad6fc5381p+1};
        P7[10] = {-0x1.ebef2ef3362c1p+1, -0x1.7f51dba17badap+1, 0x1.5b2329414984p+1};
        P7[11] = {-0x1.073ff4ee1506fp+2, -0x1.4034e6cf440bep+2, 0x1.7ddb199b9486ap+1};
        P7[12] = {-0x1.429a5323929e8p+2, -0x1.76acb1379788dp+2, 0x1.d0feb09e20abep+1};
        P7[13] = {-0x1.41e69fabab41bp+2, -0x1.34f84f33a789bp+2, 0x1.11b36f6a9becap+1};
        P7[14] = {-0x1.2f7f54dbc60f3p+2, -0x1.1b0a841d710d7p+2, 0x1.3fc622258983ap+1};
        P7[15] = {-0x1.1b5fa4e4ed8aep+2, -0x1.2d9fb5765a8cap+2, 0x1.5ed09de08f054p+1};
        const Tets T7 = {
            {{0, 12, 6, 7}},
            {{0, 7, 6, 13}},
            {{7, 6, 13, 11}},
            {{7, 8, 11, 14}},
            {{7, 8, 14, 10}},
            {{7, 13, 15, 11}},
            {{7, 14, 11, 15}},
        };
        for (const auto& t : T7) {
            REQUIRE(orient(P7[t[0]], P7[t[1]], P7[t[2]], P7[t[3]]) > 0);
        }
        auto S = StarPatch::make(T7, P7);
        REQUIRE(S);
        REQUIRE(place_centre(*S));
        CHECK(boundary_winding(*S) == 2);
    }

    // Part 2: full 1-operation VolumeMap on #267666 op 17051 (13 vertices, 15 tets, collapse 1->7).
    const std::vector<Eigen::Vector3d> P = {
        {-0x1.b33597541d5cp+2, -0x1.378805a417314p+2, 0x1.d4baed4a96c6ep+1},
        {-0x1.26becd1a052a7p+2, -0x1.2554d2780f7f4p+2, 0x1.ffba029a78834p+1},
        {-0x1.6b96f7fb1cf31p+2, -0x1.2a02c62e085d1p+2, 0x1.39ef31fb65c04p+0},
        {-0x1.ce47b12ce7793p+1, -0x1.a120f9a4f0c8bp+1, 0x1.3e1f91f8d3eccp-2},
        {-0x1.a30384b02df57p+2, -0x1.38a52afd9dedbp+2, 0x1.2c0be190678acp+1},
        {-0x1.c1c9b0961491ap+2, -0x1.0906ce73355c2p+2, 0x1.4p+1},
        {-0x1.58ad667d8016bp+2, -0x1.5bac713e91554p+2, 0x1.403ebf229f8e9p+1},
        {-0x1.2f7f54dbc60eep+2, -0x1.1b0a841d710d7p+2, 0x1.3fc622258983ep+1},
        {-0x1.7d7d372c40472p+1, -0x1.03d93a4b731d2p+2, 0x1.4647ad6fc5381p+1},
        {-0x1.de41cb53c80acp+1, -0x1.36c65fa850825p+2, 0x1.bf5cbf3c57f13p+0},
        {-0x1.ebef2ef3362c1p+1, -0x1.7f51dba17badap+1, 0x1.5b2329414984p+1},
        {-0x1.073ff4ee1506fp+2, -0x1.4034e6cf440bep+2, 0x1.7ddb199b9486ap+1},
        {-0x1.429a5323929e8p+2, -0x1.76acb1379788dp+2, 0x1.d0feb09e20abep+1},
    };
    const Tets Tb = {
        {{2, 4, 7, 5}},
        {{2, 4, 6, 7}},
        {{0, 4, 5, 7}},
        {{0, 1, 6, 7}},
        {{0, 4, 7, 6}},
        {{1, 6, 7, 11}},
        {{1, 8, 11, 7}},
        {{1, 8, 7, 10}},
        {{7, 3, 10, 8}},
        {{7, 3, 8, 9}},
        {{11, 6, 7, 9}},
        {{11, 8, 9, 7}},
        {{2, 6, 9, 7}},
        {{2, 3, 7, 9}},
        {{0, 12, 6, 1}},
    };

    SurfaceHistory sh;
    sh.vertices = P;
    sh.vertex_alive.assign(P.size(), 1);
    sh.faces = {
        {{0, 12, 1}},
        {{0, 1, 7}},
        {{0, 5, 7}},
        {{2, 6, 4}},
        {{1, 8, 10}},
        {{1, 8, 11}},
        {{1, 10, 7}},
        {{1, 6, 11}},
        {{2, 3, 7}},
        {{2, 5, 7}},
        {{11, 8, 9}},
        {{11, 6, 9}},
        {{2, 6, 9}},
        {{12, 1, 6}},
        {{7, 3, 10}},
    };
    sh.face_alive.assign(sh.faces.size(), 1);
    Edit se;
    se.kind = EditKind::collapse_edge;
    se.v = {1, 7};
    sh.edits.push_back(se);

    VolumeHistory vh;
    vh.regions = {{0}};
    vh.tag_names[0] = "mat0";
    vh.surface = surface_key(sh);
    VolumeEdit ve;
    ve.op = VolumeOp::collapse;
    ve.first_edit = 0;
    ve.n_edits = 1;
    for (uint64_t v = 0; v < P.size(); ++v) {
        ve.vertices.push_back(v);
        ve.surface_before.push_back(v);
        ve.surface_after.push_back(v == 1 ? history::kNoVertex : v);
    }
    ve.positions = P;
    ve.tets = Tb;
    ve.regions.assign(Tb.size(), 0);
    for (uint32_t ti = 0; ti < Tb.size(); ++ti) {
        Tet t = Tb[ti];
        if (!contains(t, 1)) continue;
        ve.removed.push_back(ti);
        if (contains(t, 7)) continue;
        std::replace(t.begin(), t.end(), Vid(1), Vid(7));
        ve.added.push_back(t);
        ve.added_regions.push_back(0);
    }
    ve.op_vertices = {1, 7};
    vh.edits.push_back(ve);

    VolumeMap vm(sh, vh);
    vm.build_all();
    REQUIRE(vm.stats().built == 1);
    REQUIRE(vm.stats().failed == 0);
    CHECK(vm.stats().real_rejected_winding == 1);
    CHECK(stats_report(vm.stats())["real_rejected_winding"] == 1);

    // Sample interior points across all 15 pre-collapse tets (including near v7 and v1) and
    // verify forward + backward round-trips succeed with 0 through_failed and 0 uncertified.
    std::vector<VolumePoint> pts;
    const std::array<Eigen::Vector4d, 5> barys = {
        Eigen::Vector4d(0.25, 0.25, 0.25, 0.25),
        Eigen::Vector4d(0.70, 0.10, 0.10, 0.10),
        Eigen::Vector4d(0.10, 0.70, 0.10, 0.10),
        Eigen::Vector4d(0.10, 0.10, 0.70, 0.10),
        Eigen::Vector4d(0.10, 0.10, 0.10, 0.70),
    };
    for (const auto& t : Tb) {
        for (const auto& b : barys) {
            VolumePoint vp;
            vp.position = b[0] * P[t[0]] + b[1] * P[t[1]] + b[2] * P[t[2]] + b[3] * P[t[3]];
            vp.region = 0;
            pts.push_back(vp);
        }
    }
    const auto out = vm.to_output(pts);
    const auto back = vm.to_input(out);
    REQUIRE(back.size() == pts.size());
    CHECK(vm.stats().through_failed == 0);
    CHECK(vm.stats().uncertified == 0);
    for (size_t i = 0; i < pts.size(); ++i) {
        CHECK((back[i].position - pts[i].position).norm() < 1e-12);
    }
}

TEST_CASE("volume-tracking-keeps-region-via-adaptive-precision", "[volume_map]")
{
    // Regression test from Thingi10K 90273: a point in region 0 ("mat0") maps into an ultra-thin,
    // small mat0 tet adjacent to mat1 across a slanted interface. Double rounding shifts the
    // Euclidean image across the interface into mat1 by more than TetLocator::locate()'s
    // 1e-9 * tet_size slack, so locate(pos, mat0) falls back to own=false and returns a mat1 tet.
    // VolumeTracking::map_points() must escalate image precision via VolumeMap until the exact
    // image lands inside a mat0 tet (and store enough barycentric tail terms), and must never
    // silently return a tet of another region (counting tet_wrong_region instead).
    using namespace wmtk::history;
    using Q = wmtk::Rational;

    const Eigen::Vector3d v0(10.0, 10.0, 10.0);
    const Eigen::Vector3d v1(10.0 + 1e-8, 10.0, 10.0 + 3e-9);
    const Eigen::Vector3d v2(10.0, 10.0 + 1e-8, 10.0 + 7e-9);
    // 1 ULP below v0: T0 stays strictly positive (orient > 0), thickness ~1.78e-15.
    const Eigen::Vector3d v3_after(10.0, 10.0, std::nextafter(10.0, 0.0));
    const Eigen::Vector3d v3_before(10.0, 10.0, std::nextafter(v3_after.z(), 0.0));
    const Eigen::Vector3d v4(10.0, 10.0, 10.0 + 1e-8);

    // Extra distant anchor tets (mat1 and mat0) so bbox diagonal ~17 -> 2^-50 * diag ~1.5e-14,
    // larger than 0.5 ULP at 10.0 (~8.9e-16), allowing VolumeMap::to_output() to certify at L=0
    // (plain double, tail.empty()) in Case 1 while its double position still crosses into mat1.
    const Eigen::Vector3d a0(0.0, 0.0, 0.0);
    const Eigen::Vector3d a1(1.0, 0.0, 0.0);
    const Eigen::Vector3d a2(0.0, 1.0, 0.0);
    const Eigen::Vector3d a3(0.0, 0.0, 1.0);
    const Eigen::Vector3d b0(2.0, 0.0, 0.0);
    const Eigen::Vector3d b1(3.0, 0.0, 0.0);
    const Eigen::Vector3d b2(2.0, 1.0, 0.0);
    const Eigen::Vector3d b3(2.0, 0.0, 1.0);

    REQUIRE(volume::orient(v0, v2, v1, v3_before) > 0);
    REQUIRE(volume::orient(v0, v2, v1, v3_after) > 0);
    REQUIRE(volume::orient(v0, v1, v2, v4) > 0);
    REQUIRE(volume::orient(a0, a1, a2, a3) > 0);
    REQUIRE(volume::orient(b0, b1, b2, b3) > 0);

    auto make_mesh = [&](const Eigen::Vector3d& v3_pos, const bool corrupt_t0_to_mat1) {
        const std::vector<Eigen::Vector3d> V =
            {v0, v1, v2, v3_pos, v4, a0, a1, a2, a3, b0, b1, b2, b3};
        MeshData m;
        m.V.resize(int64_t(V.size()), 3);
        for (size_t i = 0; i < V.size(); ++i) m.V.row(int64_t(i)) = V[i].transpose();
        CellData block;
        block.connectivity.resize(4, 4);
        block.connectivity.row(0) << 0, 2, 1, 3; // T0: mat0 sliver (unless corrupted)
        block.connectivity.row(1) << 0, 1, 2, 4; // T1: mat1 neighbor
        block.connectivity.row(2) << 5, 6, 7, 8; // T2: distant mat1 anchor
        block.connectivity.row(3) << 9, 10, 11, 12; // T3: distant mat0 anchor
        DataMatrix<uint8_t> tags(4, 2);
        tags.setZero();
        tags(0, corrupt_t0_to_mat1 ? 1 : 0) = 1;
        tags(1, 1) = 1;
        tags(2, 1) = 1;
        tags(3, 0) = 1;
        block.attributes["tags"] = {tags, {"mat0", "mat1"}};
        m.cells[CellType::Tetrahedron] = std::move(block);
        return m;
    };

    const MeshData m_in = make_mesh(v3_before, false);
    const MeshData m_out = make_mesh(v3_after, false);

    // 1-op smooth history moving v3 from v3_before to v3_after (and a second no-op scale box via
    // anchor vertex move so VolumeMap's operations box has diagonal ~17).
    SurfaceHistory sh;
    sh.vertices = {v0, v1, v2, v3_before, v4, a0, a1, a2, a3};
    sh.vertex_alive.assign(sh.vertices.size(), 1);
    sh.faces = {
        {{0, 1, 2}}, // interface
        {{0, 2, 3}},
        {{2, 1, 3}},
        {{1, 0, 3}},
        {{0, 1, 4}},
        {{1, 2, 4}},
        {{2, 0, 4}},
        {{5, 6, 7}},
        {{5, 6, 8}},
        {{6, 7, 8}},
        {{7, 5, 8}},
    };
    sh.face_alive.assign(sh.faces.size(), 1);
    {
        Edit e;
        e.kind = EditKind::move_vertices;
        e.moves.push_back({3, v3_after});
        sh.edits.push_back(e);
    }

    VolumeHistory vh;
    vh.regions = {{0}, {1}};
    vh.tag_names[0] = "mat0";
    vh.tag_names[1] = "mat1";
    vh.surface = surface_key(sh);
    {
        VolumeEdit ve;
        ve.op = VolumeOp::smooth;
        ve.first_edit = 0;
        ve.n_edits = 1;
        ve.vertices = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        ve.positions = {v0, v1, v2, v3_before, v4, a0, a1, a2, a3};
        ve.surface_before = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        ve.surface_after = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        ve.moved = {{3, v3_after}};
        ve.tets = {{{0, 2, 1, 3}}, {{0, 1, 2, 4}}, {{5, 6, 7, 8}}};
        ve.regions = {0, 1, 1};
        ve.op_vertices = {3};
        vh.edits.push_back(ve);
    }

    // Pick a point strictly inside T0 (mat0) whose exact image after moving v3 to v3_after
    // rounds in double precision strictly into T1 (mat1), bypassing locate(pos, mat0).
    auto out_tmd = std::make_shared<TetMeshData>(tet_mesh_data(m_out));
    const uint32_t g_mat0 = out_tmd->groups[0];
    const uint32_t g_mat1 = out_tmd->groups[1];
    REQUIRE(g_mat0 != g_mat1);
    TetLocator out_loc(out_tmd);

    TetPoint tp_case1;
    tp_case1.tet = 0;
    bool found_seed = false;
    VolumeTracking vt_probe(sh, vh, m_in, m_out);
    for (int k = 1; k <= 50 && !found_seed; ++k) {
        const double w3 = 0.005 * k;
        const double w0 = (1.0 - w3) * 0.31;
        const double w1 = (1.0 - w3) * 0.37;
        const double w2 = 1.0 - w3 - w0 - w1;
        Eigen::Vector4d b(w0, w1, w2, w3);
        const Eigen::Vector3d p_in = b[0] * v0 + b[1] * v2 + b[2] * v1 + b[3] * v3_before;
        if (!volume::inside(p_in, v0, v2, v1, v3_before)) continue;
        VolumePoint vp;
        vp.position = p_in;
        vp.region = 0;
        const auto mapped = vt_probe.map().to_output({vp});
        if (!mapped[0].tail.empty() || mapped[0].exact) continue;
        const auto [lt, lb] = out_loc.locate(mapped[0].position, g_mat0);
        (void)lb;
        if (lt >= 0 && out_tmd->groups[size_t(lt)] == g_mat1) {
            tp_case1.bary = b;
            found_seed = true;
        }
    }
    REQUIRE(found_seed);

    // Case 1: VolumeMap returns plain double (tail.empty()) that rounds into mat1.
    // Adaptive precision escalation must recover T0 (mat0) with barycentric tail terms.
    VolumeTracking vt(sh, vh, m_in, m_out);
    const auto out1 = vt.to_output({tp_case1});
    REQUIRE(out1.size() == 1);
    REQUIRE(out1[0].tet == 0);
    CHECK(vt.output_mesh().groups[out1[0].tet] == g_mat0);
    CHECK(!out1[0].tail.empty());
    CHECK(vt.map().stats().tet_wrong_region == 0);
    CHECK(vt.map().stats().tet_uncertified == 0);
    CHECK(vt.map().stats().uncertified == 0);
    const auto back1 = vt.to_input(out1);
    REQUIRE(back1.size() == 1);
    REQUIRE(back1[0].tet == 0);
    CHECK(vt.input_mesh().groups[back1[0].tet] == vt.input_mesh().groups[0]);
    const Eigen::Vector3d p_in1 = tp_case1.bary[0] * v0 + tp_case1.bary[1] * v2 +
                                  tp_case1.bary[2] * v1 + tp_case1.bary[3] * v3_before;
    const Eigen::Vector3d p_back1 = back1[0].bary[0] * v0 + back1[0].bary[1] * v2 +
                                    back1[0].bary[2] * v1 + back1[0].bary[3] * v3_before;
    CHECK((p_back1 - p_in1).norm() < 1e-15);
    CHECK(vt.map().stats().tet_wrong_region == 0);

    // Case 2: already-tailed VolumePoint (tight source_accuracy forces tail.size() >= 1) whose
    // rounded double position still lands in mat1. Must locate in mat0 directly via exact position.
    VolumeMapOptions tight_opts;
    tight_opts.source_accuracy = 0x1p-60;
    VolumeTracking vt_tight(sh, vh, m_in, m_out, tight_opts);
    const auto out2 = vt_tight.to_output({tp_case1});
    REQUIRE(out2.size() == 1);
    REQUIRE(out2[0].tet == 0);
    CHECK(vt_tight.output_mesh().groups[out2[0].tet] == g_mat0);
    CHECK(!out2[0].tail.empty());
    CHECK(vt_tight.map().stats().tet_wrong_region == 0);

    // Case 3: corrupted output mesh where no mat0 tet holds the exact image (T0 re-tagged mat1,
    // while T3 remains mat0). Must NOT return a mat1 tet; must return kNoId and count
    // tet_wrong_region == 1.
    const MeshData m_out_wrong = make_mesh(v3_after, true);
    VolumeTracking vt_wrong(sh, vh, m_in, m_out_wrong);
    const auto out3 = vt_wrong.to_output({tp_case1});
    REQUIRE(out3.size() == 1);
    CHECK(out3[0].tet == kNoId);
    CHECK(vt_wrong.map().stats().tet_wrong_region == 1);
    CHECK(stats_report(vt_wrong.map().stats())["tet_wrong_region"] == 1);
}

TEST_CASE("volume-surface-rest-keeps-unlabeled-region", "[tracking][volume-map]")
{
    using namespace wmtk::history;
    using namespace wmtk::components::tracking;

    // Two regions sharing the interface z = 0:
    //   mat0 (z >= 0): outer tet (0,1,2,3) subdivided around interior vertex 4 into 4 positive tets
    //   mat1 (z <= 0): tet (0,2,1,5) below z = 0
    // Smoothing interior vertex 4 touches only mat0 (!multi_region, R1 = {0,0,0,0}) while keeping
    // the boundary of mat0 stationary. An unlabeled (kAnyRegion) triangle inside mat0 U mat1
    // spanning z in [-0.8, +0.8] is split at z = 0: the z > 0 part lies in mat0 tets (labeled 0),
    // while the remainder in z < 0 lies strictly in mat1 and must stay kAnyRegion (NOT 0).
    const Eigen::Vector3d v0(0, 0, 0), v1(2, 0, 0), v2(0, 2, 0), v3(0, 0, 2);
    const Eigen::Vector3d v4(0.4, 0.4, 0.6), v4_after(0.5, 0.45, 0.65);
    const Eigen::Vector3d v5(0, 0, -2);

    SurfaceHistory sh;
    sh.vertices = {v0, v1, v2, v3, v5};
    sh.vertex_alive.assign(5, 1);
    sh.faces = {
        {{0, 1, 2}}, // interface z = 0
        {{0, 1, 3}},
        {{1, 2, 3}},
        {{2, 0, 3}},
        {{0, 2, 4}},
        {{2, 1, 4}},
        {{1, 0, 4}},
    };
    sh.face_alive.assign(sh.faces.size(), 1);

    VolumeHistory vh;
    vh.regions = {{0}, {1}};
    vh.tag_names[0] = "mat0";
    vh.tag_names[1] = "mat1";
    vh.surface = surface_key(sh);
    {
        // Single-region interior smooth strictly in mat0 (!multi_region, R1 = {0,0,0,0}).
        VolumeEdit ve;
        ve.op = VolumeOp::smooth;
        ve.first_edit = 0;
        ve.n_edits = 0;
        ve.vertices = {0, 1, 2, 3, 4};
        ve.positions = {v0, v1, v2, v3, v4};
        ve.surface_before = {0, 1, 2, 3, kNoVertex};
        ve.surface_after = {0, 1, 2, 3, kNoVertex};
        ve.moved = {{4, v4_after}};
        ve.tets = {
            {{0, 1, 2, 4}},
            {{0, 3, 1, 4}},
            {{0, 2, 3, 4}},
            {{1, 3, 2, 4}},
        };
        ve.regions = {0, 0, 0, 0};
        ve.op_vertices = {4};
        vh.edits.push_back(ve);
    }

    VolumeMap vmap(sh, std::move(vh));

    // Unlabeled triangle strictly inside mat0 U mat1 on plane y = 0.2, crossing z = 0.
    VolumeSurfaceMesh in;
    in.vertices.resize(3);
    in.vertices[0].position = Eigen::Vector3d(0.2, 0.2, 0.8);
    in.vertices[1].position = Eigen::Vector3d(0.8, 0.2, 0.8);
    in.vertices[2].position = Eigen::Vector3d(0.2, 0.2, -0.8);
    in.triangles.push_back({{{0, 1, 2}}, 0, VolumePoint::kAnyRegion});

    for (const bool fwd : {true, false}) {
        VolumeSurfaceStats st;
        const VolumeSurfaceMesh out =
            fwd ? vmap.surfaces_to_output(in, &st, true) : vmap.surfaces_to_input(in, &st, true);
        REQUIRE(!out.triangles.empty());
        CHECK(st.ops_failed == 0);
        CHECK(st.inconsistent_vertices == 0);
        CHECK(st.stage0_unresolved == 0);
        CHECK(st.stage0_tri_unresolved == 0);

        size_t n_in_mat0 = 0, n_in_mat1 = 0;
        for (const auto& t : out.triangles) {
            const Eigen::Vector3d c =
                (out.vertices[t.v[0]].position + out.vertices[t.v[1]].position +
                 out.vertices[t.v[2]].position) /
                3.0;
            if (c.z() > 1e-6) {
                ++n_in_mat0;
                CHECK(t.region == 0);
            } else if (c.z() < -1e-6) {
                ++n_in_mat1;
                // Remainder strictly in mat1 (outside the mat0 op) must stay unlabeled, NOT 0.
                CHECK(t.region == VolumePoint::kAnyRegion);
            }
        }
        CHECK(n_in_mat0 > 0);
        CHECK(n_in_mat1 > 0);
    }
}
