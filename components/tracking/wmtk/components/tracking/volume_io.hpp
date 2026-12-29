#pragma once

#include <wmtk/MeshData.hpp>
#include <wmtk/utils/Rational.hpp>

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace wmtk::components::tracking {

/// A tet mesh as a MeshData holds it (tet_mesh_data()): a tet per row of its tets, in their order
/// -- for a file, the rows io::read_mesh gives, by element tag, which for one io::write_mesh
/// wrote is the row it was given -- with the names of the physical groups that list it, the
/// columns of its `tags` (simwild's: a group per tag the tet has, "ambient" for the untagged
/// ones), as an index into the sets of names there are.
struct TetMeshData
{
    std::vector<Eigen::Vector3d> vertices;
    std::vector<std::array<uint64_t, 4>> tets;
    std::vector<uint32_t> groups;
    std::vector<std::set<std::string>> group_sets;
};
/// The tets of `m` (its Tetrahedron block) and their groups (its `tags`), as io::read_mesh
/// reads a file and the memory route passes a mesh. Throws if it has no tets.
TetMeshData tet_mesh_data(const MeshData& m);
/// A gmsh file, by io::read_mesh, its error naming the file.
MeshData read_tet_mesh(const std::string& path);
/// tet_mesh_data(read_tet_mesh(path)).
TetMeshData read_tet_msh(const std::string& path);

/// Point location in a tet mesh, by a grid over the tets' boxes: the tet holding a point, exactly
/// (volume::locate_in's rules), or one it is out of by a rounding -- across a side of the grid's
/// cells, or of the mesh's box, too.
class TetLocator
{
public:
    /// Shares the mesh, so a locator copied or moved keeps finding in it.
    explicit TetLocator(std::shared_ptr<const TetMeshData> m);
    const TetMeshData& mesh() const { return *m_mesh; }
    /// The tet and the point's barycentric coordinates in it; tet -1 if no tet is near, or p is
    /// not a number.
    std::pair<int64_t, Eigen::Vector4d> locate(const Eigen::Vector3d& p) const;
    /// locate(), preferring a tet in group set `group` among those holding p to a rounding (a
    /// point on a face between two regions); any tet if none of the group does.
    std::pair<int64_t, Eigen::Vector4d> locate(const Eigen::Vector3d& p, uint32_t group) const;
    /// Exact rational point location for fallback when locate() returned -1 on a point with tail
    /// or exact coordinates: searches candidates covering both `x` and the rounding of `hint`
    /// expanded by `search_pad`, preferring `group` when `group != uint32_t(-1)`.
    std::pair<int64_t, std::array<wmtk::Rational, 4>> locate_exact(
        const Eigen::Vector3d& hint,
        const std::array<wmtk::Rational, 3>& x,
        const Eigen::Vector3d& search_pad,
        uint32_t group = uint32_t(-1),
        bool own_only = false) const;
    /// Fallback when locate() returned -1 for a plain-double point: finds a tet intersecting the
    /// exact IEEE-754 half-ULP rounding box of `p`, preferring `group` when `group != uint32_t(-1)`.
    /// When `exact_bary` is non-null and a tet is found, stores the exact rational barycentric
    /// coordinates of the closest point in the tet inside the ULP box. When `own_only` is true
    /// and `group != uint32_t(-1)`, only considers tets in `group`.
    std::pair<int64_t, Eigen::Vector4d> locate_within_ulp(
        const Eigen::Vector3d& p,
        uint32_t group = uint32_t(-1),
        std::array<wmtk::Rational, 4>* exact_bary = nullptr,
        bool own_only = false) const;
    /// Whether a tet in group set `group` holds p, its faces included, to a rounding: a point
    /// on a face between two regions is in both.
    bool in_group(const Eigen::Vector3d& p, uint32_t group) const;

private:
    std::vector<uint32_t> candidates_in_box(
        const Eigen::Vector3d& box_lo,
        const Eigen::Vector3d& box_hi) const;
    std::shared_ptr<const TetMeshData> m_mesh;
    Eigen::Vector3d m_lo = Eigen::Vector3d::Zero();
    double m_h = 1;
    /// A rounding of the largest tet: the farthest a point is from a tet it is a rounding off.
    double m_eps = 0;
    std::array<int64_t, 3> m_n = {{1, 1, 1}};
    std::vector<std::vector<uint32_t>> m_cells;
};

} // namespace wmtk::components::tracking
