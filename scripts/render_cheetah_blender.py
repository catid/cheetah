"""Cheetah 5+3 hero. Run with Blender in background mode, with options after --.

The top half of this module is also the compositor's camera, geometry and clock.
All transforms are functions of the requested frame, including for sparse renders.
"""

import argparse
import colorsys
import math
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import cos, sin, radians

try:
    import bpy
    import bmesh
    from mathutils import Matrix, Vector
except ImportError:
    bpy = None


WIDTH, HEIGHT, FPS, TOTAL_FRAMES = 840, 276, 18, 270
FONT_DIR = "/usr/share/fonts/truetype/dejavu"
BOLD = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
BG, PLATE, WELL = "#0f172a", "#080d1a", "#0b1220"
IDLE, SKY, GOLD, ROSE, PINK, GREEN = (
    "#1e3a5f", "#38bdf8", "#fbbf24", "#f43f5e", "#ec4899", "#10b981"
)
ICE, LIGHT_GOLD, MINT = "#e0f2fe", "#fde68a", "#6ee7b7"
# Side, chamfer, front, top, highlight. Reuse a few inks for the middle band.
TITANIUM = ("#131c2e", "#243452", "#1e293b", "#2c3b55", "#3d5070")
DATA = ("#075985", "#0369a1", "#0284c7", SKY, "#7dd3fc")
PARITY = ("#92400e", "#b45309", "#d97706", GOLD, LIGHT_GOLD)
ERASED = ("#9f1239", "#be123c", "#e11d48", "#fb7185", "#fda4af")
CORRUPT = ("#831843", "#be185d", "#db2777", "#f472b6", "#f9a8d4")
HEALED = ("#065f46", "#047857", "#059669", "#34d399", MINT)
AMBER = ("#92400e", "#d97706", "#f59e0b", GOLD, LIGHT_GOLD)
SPRING = ("#047857", "#059669", GREEN, "#34d399", MINT)
CYAN = ("#155e75", "#0e7490", "#06b6d4", "#22d3ee", "#67e8f9")
BANDS = (0.0, 0.44, 0.62, 0.83, 0.925)


def srgb_to_linear(c):
    v = c / 255.0
    return ((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92


@lru_cache(None)
def srgb_hex(hex_str):
    return tuple(map(srgb_to_linear, bytes.fromhex(hex_str.lstrip("#")))) + (1.0,)


def mix(a, b, t):
    return a + (b - a) * t


def blend(a, b, t):
    return tuple(mix(x, y, t) for x, y in zip(a, b))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


def unit(v):
    length = math.hypot(*v)
    return tuple(c / length for c in v)


KEY = unit((0.42, -0.45, 0.79))
LENS, SENSOR = 65.0, 36.0
AZ, EL = radians(11.5), radians(16.5)
TARGET = (-0.19, 0.0, 0.755)
DISTANCE = 18.7
FORWARD = (sin(AZ)*cos(EL), cos(AZ)*cos(EL), -sin(EL))
CAMERA = tuple(x - DISTANCE*d for x, d in zip(TARGET, FORWARD))
# Roll just enough to level the long X rail. Blender's local camera looks down -Z.
UP = unit(cross((1, 0, 0), FORWARD))
RIGHT = cross(FORWARD, UP)


def project_world_to_pixel(pt, width=WIDTH, height=HEIGHT):
    """Continuous raster coordinates with (0, 0) at the upper left image edge."""
    ray = tuple(x - c for x, c in zip(pt, CAMERA))
    scale = width * LENS / (SENSOR * dot(ray, FORWARD))
    return width/2 + scale*dot(ray, RIGHT), height/2 - scale*dot(ray, UP)


NAMES = ("D1", "D2", "D3", "D4", "D5", "P1", "P2", "P3")
X = tuple((i - 3.5)*1.125 + (-0.12 if i < 5 else 0.12) for i in range(8))
# Small toe-in compensates for perspective across a very wide, shallow banner.
YAW = tuple(radians(max(-3, 10 - 2.2*i)) for i in range(8))
W, D, H, CUT = 0.795, 0.49, 1.001, 0.042
BRIDGE = (X[4] + X[5])/2
RACK_HALF = 4.685
RACK_PARTS = (
    # Name, center, dimensions, 45-degree chamfer
    ("K chassis", ((BRIDGE-.11-RACK_HALF)/2, 0, -.10),
     (RACK_HALF+BRIDGE-.11, .89, .20), .025),
    ("R chassis", ((BRIDGE+.11+RACK_HALF)/2, 0, -.10),
     (RACK_HALF-BRIDGE-.11, .89, .20), .025),
    ("Coupling", (BRIDGE, 0, -.083), (.22, .91, .234), .018),
)
FEET = tuple(("Foot", (x, -.14, -.206), (.31, .49, .026), .008)
             for x in (-4.36, BRIDGE-.3, BRIDGE+.3, 4.36))
SHADOW = ("Contact", (.06, .05, -.235), (9.41, .95, .032), .015)
# Badge coordinates in the D5 front plane. The point faces up.
TRIANGLE = ((-.148, -.117), (.148, -.117), (0, .148))
BADGE_DEPTH = .046
SPLIT_AT, CRACK_AT = .008, .08


def local_point(i, p):
    x, y, z = p
    a = YAW[i]
    return X[i]+x*cos(a)-y*sin(a), x*sin(a)+y*cos(a), z


def badge_center(t):
    # Keep the entire badge in front of the passing reader and above the cap.
    return (.17, -D/2-.22, H+.21+.055*t)


def bounds(points):
    xs, ys = zip(*(project_world_to_pixel(p) for p in points))
    return min(xs), min(ys), max(xs), max(ys)


def box_vertices(center, dims, chamfer=0):
    """All extreme vertices of the one-segment beveled box used by bmesh."""
    for signs in product((-1, 1), repeat=3):
        for face in range(3 if chamfer else 1):
            yield tuple(c + s*(d/2 - (chamfer if j != face else 0))
                        for j, (c, s, d) in enumerate(zip(center, signs, dims)))


@lru_cache(None)
def shard_bounds(i):
    return bounds(local_point(i, p) for p in box_vertices(
        (0, 0, H/2), (W, D, H), CUT))


def rack_bounds():
    return bounds(v for _, c, dims, cut in RACK_PARTS + FEET for v in box_vertices(c, dims, cut))


def label_height(i):
    # Compensate for perspective and cap-line tilt at the left end of the rack.
    return min(.333, .297+.010*i)


def warning_bounds(t=1.0):
    x, y, z = badge_center(t)
    return bounds(local_point(4, (x+t*u, y+t*v, z+t*w))
                  for u, w in TRIANGLE for v in (-BADGE_DEPTH/2, BADGE_DEPTH/2))


def top_anchor(i):
    return project_world_to_pixel(local_point(i, (0, 0, H)))


def zone_centers():
    return tuple((top_anchor(a)[0]+top_anchor(b)[0])/2 for a, b in ((0, 4), (5, 7)))


@dataclass(frozen=True)
class Arch:
    source: int
    target: int
    port: float
    rise: float

    @property
    def name(self):
        return NAMES[self.source] + " -> " + NAMES[self.target]

    def controls(self, height=1., shift=0.):
        # Pull the handles apart as D2 drops. The nearly vertical arrival
        # clears D3 while the apex stays at the same screen height.
        a = (X[self.source], 0., H)
        b = local_point(self.target, (self.port+shift, 0., H*height))
        z = H + 4*self.rise/3
        drop = 1-clamp(height)
        h1 = (mix(b[0], a[0], mix(2/3, .94, drop)), 0., z-.265*drop)
        h2 = (mix(b[0], a[0], (1-drop)**2/3-.018*drop), b[1], z+.59*drop)
        return a, h1, h2, b

    def frame_controls(self, s):
        if self.target == 1:
            return self.controls(height=s['rebuild'])
        return self.controls(shift=s['crown_x'])

    def point(self, t, controls=None):
        return point_and_tangent(controls or self.controls(), t)[0]

    def peak(self):
        # Perspective shifts the highest raster point slightly toward the camera.
        a, b = 0., 1.
        for _ in range(55):
            u, v = mix(a, b, 1/3), mix(a, b, 2/3)
            if project_world_to_pixel(self.point(u))[1] < project_world_to_pixel(self.point(v))[1]:
                b = v
            else:
                a = u
        return project_world_to_pixel(self.point((a+b)/2))


# Screen clearance takes precedence over nominal world rises at 81 px/unit.
# The longer D5 path lands farther left so the nested paths never cross.
ARCHES = (Arch(5, 4, .225, .25), Arch(6, 4, -.235, .398), Arch(7, 1, 0, .604))
RIBBON_HALF = .0275
DIAMOND = .052


def point_and_tangent(controls, t):
    """Evaluate the same cubic and its derivative direction as the Bezier path."""
    a, b, c, d = controls
    ab, bc, cd = blend(a, b, t), blend(b, c, t), blend(c, d, t)
    u, v = blend(ab, bc, t), blend(bc, cd, t)
    return blend(u, v, t), unit(tuple(y-x for x, y in zip(u, v)))


def clamp(t):
    return max(0., min(1., t))


def smootherstep(t):
    t = clamp(t)
    return t**3 * (t*(6*t-15)+10)


def ease(f, start, end):
    return smootherstep((f-start)/(end-start))


def magnetic_settle(t, overshoot=.035):
    """Soft start, cubic ease-out to the cushion, then a quiet return to 1."""
    t = clamp(t)
    if t < .78:
        u = (t/.78)**1.32
        return (1+overshoot)*(1-(1-u)**3)
    return 1 + overshoot*(1-smootherstep((t-.78)/.22))


def scan_state(f):
    if 8 <= f <= 45:
        t = (f-8)/37
        # Shift the center of the sweep to D4 on the storyboard's frame 26.
        u = smootherstep(t - .13*t*(1-t))
        return mix(X[0], X[-1], u), magnetic_settle((f-8)/6)*(1-ease(f, 41, 45))
    if 126 <= f <= 156:
        return mix(X[0], X[4], ease(f, 126, 146)), magnetic_settle((f-126)/6)*(1-ease(f, 150, 156))
    return X[0], 0.


def get_hud_state(f):
    """Single random-access clock for both scripts. Indices are zero based."""
    if not 0 <= f < TOTAL_FRAMES:
        raise ValueError(f"Frame {f} outside 0..{TOTAL_FRAMES-1}")
    act = sum(f >= start for start in (54, 74, 126, 152, 189))
    calls = {}
    if 68 <= f <= 148:
        calls[1] = "erased"
    if 90 <= f <= 151:
        calls[4] = "corrupt" if f < 142 else "located"
    if 189 <= f <= 251:
        calls = {1: "rebuilt", 4: "healed"}
    scan_x, scan = scan_state(f)
    reset = ease(f, 252, 269)
    split = ease(f, 77, 92)
    shear = split*(1-ease(f, 159, 168))
    warning = split*(1-ease(f, 152, 160))
    rebuild = mix(.06, 1., magnetic_settle((f-162)/20, .03/.94))
    height = 1. if f < 62 else (0. if f < 162 else rebuild)
    label = 1-ease(f, 57, 62) if f < 62 else ease(height, .42, .80)
    return dict(
        act=act, pills=calls, scan_x=scan_x, scan=scan, verify=126 <= f <= 156,
        erase=ease(f, 54, 62), lift=.09*magnetic_settle((f-54)/8),
        debris=clamp((f-62)/24), bay=ease(f, 64, 74),
        vacancy=ease(f, 64, 74)*(1-ease(f, 154, 161)),
        vacancy_pos=blend((.10, .58, .45), (.06, .34, .47), ease(f, 76, 86)),
        corrupt=ease(f, 74, 92), shear=shear, crown_x=.075*shear if shear >= SPLIT_AT else 0.,
        crack=ease(shear, CRACK_AT, .85), warning=warning if warning >= .02 else 0.,
        lock=ease(f, 142, 152)*(1-ease(f, 154, 162)),
        energy=ease(f, 144, 154)*(1-ease(f, 176, 188)),
        parity_led=ease(f, 138, 144)*(1-ease(f, 186, 189)),
        arc_start=ease(f, 176, 188), arc_end=ease(f, 152, 162),
        arc_width=magnetic_settle((f-152)/14),
        arrival=ease(f, 162, 165)*(1-ease(f, 184, 188)),
        pulses=(ease(f, 154, 176), ease(f, 158, 180)),
        rebuild=rebuild, d2_height=height, d2_label=label if label >= .02 else 0.,
        amber=ease(f, 160, 164), mint=ease(f, 164, 169), settle=ease(f, 169, 176),
        fix=ease(f, 160, 176), border=ease(f, 160, 168), reset=reset,
    )


def frame_list(value):
    frames = [int(token) for token in value.split(",")]
    if any(f < 0 or f >= TOTAL_FRAMES for f in frames):
        raise argparse.ArgumentTypeError("Frame numbers must be in 0..269")
    return frames


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="/tmp/wh3_blender/cheetah/frames_raw")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=TOTAL_FRAMES-1)
    parser.add_argument("--frames", type=frame_list)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    args = parser.parse_args(argv)
    if min(args.samples, args.width, args.height) < 1:
        parser.error("Samples and dimensions must be positive")
    if args.frames is None:
        if not 0 <= args.start_frame <= args.end_frame < TOTAL_FRAMES:
            parser.error("Expected 0 <= start <= end <= 269")
        args.frames = range(args.start_frame, args.end_frame+1)
    return args


# ---- Blender scene primitives ------------------------------------------------

def link_object(name, data=None, pos=(0, 0, 0), parent=None, material=None):
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    obj.location = pos
    if material:
        data.materials.append(material)
    return obj


def configure(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'GPU'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == 'OPTIX')
    if not any(d.use for d in prefs.devices):
        raise RuntimeError("No OptiX device found")
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.use_animated_seed = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.pixel_filter_type = 'BLACKMAN_HARRIS'
    scene.cycles.filter_width = 1.15
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.dither_intensity = 0.0
    scene.render.film_transparent = False
    scene.render.use_motion_blur = False
    # Rebuild Cycles' material bindings when hidden geometry returns. Reusing
    # the cached scene can render a black D5 after the split-to-solid swap.
    scene.render.use_persistent_data = False
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 0, TOTAL_FRAMES-1
    fmt = scene.render.image_settings
    fmt.file_format, fmt.color_mode, fmt.color_depth, fmt.compression = 'PNG', 'RGB', '8', 15

    world = bpy.data.worlds.new("Midnight")
    if world.node_tree is None:
        world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    sky = tree.nodes.new('ShaderNodeBackground')
    sky.inputs['Color'].default_value = srgb_hex(BG)
    sky.inputs['Strength'].default_value = 1.
    tree.links.new(sky.outputs[0], tree.nodes.new('ShaderNodeOutputWorld').inputs['Surface'])
    scene.world = world

    lens = bpy.data.cameras.new("65 mm")
    lens.type, lens.sensor_fit = 'PERSP', 'HORIZONTAL'
    lens.sensor_width, lens.lens = SENSOR, LENS
    cam = link_object("Hero", lens, CAMERA)
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = Matrix((RIGHT, UP, tuple(-x for x in FORWARD))).transposed().to_quaternion()
    scene.camera = cam
    return scene


def emitter(name, color):
    """Return both the material and its live emission color socket."""
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    emission = tree.nodes.new('ShaderNodeEmission')
    emission.inputs['Strength'].default_value = 1.
    emission.inputs['Color'].default_value = srgb_hex(color)
    out = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(emission.outputs[0], out.inputs['Surface'])
    return mat, emission.inputs['Color']


def set_ramp(ramp, colors):
    for element, color in zip(ramp.elements, colors):
        element.color = color


def stepped(name, colors, stops=BANDS, arch=None):
    mat, socket = emitter(name, colors[0])
    tree = mat.node_tree
    geo = tree.nodes.new('ShaderNodeNewGeometry')
    remap = tree.nodes.new('ShaderNodeMapRange')
    if arch is None:
        key = tree.nodes.new('ShaderNodeVectorMath')
        key.operation = 'DOT_PRODUCT'
        key.inputs[1].default_value = KEY
        tree.links.new(geo.outputs['Normal'], key.inputs[0])
        tree.links.new(key.outputs['Value'], remap.inputs['Value'])
        lo, hi = -1., 1.
    else:
        # Use horizontal distance so the color bands stay put as D2 rises.
        xyz = tree.nodes.new('ShaderNodeSeparateXYZ')
        tree.links.new(geo.outputs['Position'], xyz.inputs[0])
        tree.links.new(xyz.outputs['X'], remap.inputs['Value'])
        lo, hi = arch.point(0)[0], arch.point(1)[0]
    for label, v in zip(('From Min', 'From Max', 'To Min', 'To Max'), (lo, hi, 0., 1.)):
        remap.inputs[label].default_value = v
    node = tree.nodes.new('ShaderNodeValToRGB')
    ramp = node.color_ramp
    ramp.interpolation = 'CONSTANT'
    ramp.elements[1].position = stops[-1]
    for position in stops[1:-1]:
        ramp.elements.new(position)
    set_ramp(ramp, map(srgb_hex, colors))
    tree.links.new(remap.outputs['Result'], node.inputs['Fac'])
    tree.links.new(node.outputs['Color'], socket)
    return mat, ramp


def mesh_object(name, bm, center, mat, parent):
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = False
    mesh.update()
    return link_object(name, mesh, center, parent, mat)


def box(name, center, size, cut, mat, parent=None, slices=()):
    """Bevel before slicing. Mating faces share the identical unchamfered cut."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.)
    bmesh.ops.scale(bm, vec=Vector(size), verts=list(bm.verts))
    bm.normal_update()
    if cut:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=cut, segments=1,
                        profile=.5, affect='EDGES', clamp_overlap=True)
    for origin, normal in slices:
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=origin, plane_no=normal,
                               dist=1e-6, clear_inner=True)
        rim = [e for e in bm.edges if e.is_boundary]
        bmesh.ops.holes_fill(bm, edges=rim)
    return mesh_object(name, bm, center, mat, parent)


def prism(name, polygon, depth, center, mat, parent):
    """Extrude a flat XZ silhouette toward the camera."""
    bm = bmesh.new()
    rings = [[bm.verts.new((x, y, z)) for x, z in polygon] for y in (-depth/2, depth/2)]
    a, b = rings
    bm.faces.new(a)
    bm.faces.new(b[::-1])
    for i in range(len(a)):
        bm.faces.new((a[i-1], a[i], b[i], b[i-1]))
    return mesh_object(name, bm, center, mat, parent)


def lettering(name, font, mat, parent):
    data = bpy.data.curves.new(name, type='FONT')
    data.body, data.font = name, font
    data.align_x, data.align_y = 'CENTER', 'CENTER'
    data.fill_mode = 'BOTH'
    data.resolution_u = 12
    data.extrude = .015
    obj = link_object(name + " relief", data, parent=parent, material=mat)
    # Use actual glyph bounds, including cap overshoot, not typographic line boxes.
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    xs, ys, zs = zip(*evaluated.bound_box)
    sx = .55/(max(xs)-min(xs))
    sy = label_height(NAMES.index(name))/(max(ys)-min(ys))
    if name == "D2":
        # Bake the original type fit once. Animate the centered relief in slot
        # space, completely independent of the carrier's changing Z scale.
        mesh = bpy.data.meshes.new_from_object(evaluated)
        mesh.transform(Matrix.Diagonal((sx, sy, 1., 1.)) @ Matrix.Translation(
            (-(min(xs)+max(xs))/2, -(min(ys)+max(ys))/2, 0.)))
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.curves.remove(data)
        obj = link_object(name+" relief", mesh, (0, -D/2-.030+max(zs), H/2+.025), parent)
        obj.rotation_euler.x = math.pi/2
        return obj
    obj.scale = (sx, sy, 1.)
    obj.rotation_euler.x = math.pi/2
    obj.location = (-sx*(min(xs)+max(xs))/2, -D/2-.030+max(zs),
                    H/2+.025-sy*(min(ys)+max(ys))/2)
    return obj


def feature(obj, amount):
    """Scale a complete detail about its pivot. Empties don't hide children."""
    visible = amount > .0001
    obj.scale = (max(amount, .0001),)*3
    obj.hide_render = not visible
    for child in obj.children_recursive:
        child.hide_render = not visible


def palette(a, b, t):
    return [blend(srgb_hex(x), srgb_hex(y), t) for x, y in zip(a, b)]


def reset_palette(t):
    if t < .5:
        return palette(HEALED, CYAN, 2*t)
    return palette(CYAN, DATA, 2*t-1)


def hue_blend(a, b, t):
    """Sweep from a warm color to emerald through gold and lime."""
    def hsv(color):
        return colorsys.rgb_to_hsv(*(c/255 for c in bytes.fromhex(color[1:])))

    h, sat, val = hsv(a)
    end, sat2, val2 = hsv(b)
    rgb = colorsys.hsv_to_rgb(mix(h, end+(end < h), t), mix(sat, sat2, t), mix(val, val2, t))
    return tuple(srgb_to_linear(255*c) for c in rgb) + (1.,)


def d5_palette(s):
    if s['reset']:
        return reset_palette(s['reset'])
    if s['corrupt'] < 1:
        return palette(DATA, CORRUPT, s['corrupt'])
    if s['amber'] < 1:
        return palette(CORRUPT, AMBER, s['amber'])
    if s['mint'] < 1:
        return [hue_blend(a, b, s['mint']) for a, b in zip(AMBER, SPRING)]
    return palette(SPRING, HEALED, s['settle'])


def fragment_pose(signs, t):
    """Local pivot, Euler angles and uniform size of one D2 octant."""
    a, b, c = signs
    fan = 1-(1-smootherstep(t))**3
    size = 1-smootherstep(t**1.65)
    pos = (a*(W/4+(.095+.04*b)*fan),
           b*(D/4+(.115-.024*c)*fan),
           mix(.09, .072, smootherstep(t)) + size*(H*(2+c)/4 + (.088+.034*c)*fan))
    angles = (.55*b*fan, (.58*a*c-.17*b)*fan, .54*a*b*fan)
    return pos, angles, size


def make_rack(metal, recess, sky, gold):
    plate = emitter("Plate", PLATE)[0]
    box(*SHADOW, plate)
    for part in RACK_PARTS:
        box(*part, metal)
    # Short feet, socket liners and a continuous rail in front of the coupling.
    for foot in FEET:
        box(*foot, recess)
    for dx, color in ((-.044, sky), (.044, gold)):
        box("Bus stripe", (BRIDGE+dx, -.457, -.081), (.028, .012, .178), .004, color)
        box("Bus return", (BRIDGE+dx, 0, .035), (.028, .85, .008), .003, color)
    bar, status = emitter("Stripe status", IDLE)
    for start, end, accent in ((-4.58, BRIDGE-.16, sky), (BRIDGE+.16, 4.58, gold)):
        x, length = (start+end)/2, end-start
        box("Trim", (x, -.417, .001), (length, .027, .008), .003, accent)
    box("Bezel channel", (0, -.462, -.146), (9.16, .012, .053), .005, recess)
    box("Status", (0, -.470, -.146), (9.115, .009, .034), .003, bar)
    for i, x in enumerate(X):
        box(NAMES[i]+" socket", (x, 0, .001), (.988, .754, .022), .010, recess)
        box("Inset", (x, 0, .012), (.912, .685, .012), .005, metal)
        box("Seat", (x, 0, .018), (.885, .654, .010), .004, recess)
    return status


class Module:
    def __init__(self, i, mat, font, white, recess):
        self.i = i
        name = NAMES[i]
        self.slot = link_object(name+" slot", pos=(X[i], 0, 0))
        self.slot.rotation_euler.z = YAW[i]
        self.body = link_object(name+" carrier", parent=self.slot)
        self.solid = box(name, (0, 0, H/2), (W, D, H), CUT, mat, self.body)
        lead = self.slot if i == 1 else self.body
        if i == 4:
            # A descending plane opens a narrow gap with the specified shear.
            seam = (0, 0, .245-H/2)
            self.upper = box("D5 crown", (0, 0, H/2), (W, D, H), CUT, mat,
                             self.body, [(seam, (.23, 0, 1.))])
            self.lower = box("D5 base", (0, 0, H/2), (W, D, H), CUT, mat,
                             self.body, [(seam, (-.23, 0, -1.))])
            lead = link_object("D5 face", parent=self.body)
            self.face = lead
        self.label = lettering(name, font, white, lead)
        led, self.led = emitter(name+" front LED", IDLE)
        pip, self.pip = emitter(name+" contact", IDLE)
        self.cap = link_object(name+" port", pos=(0, 0, H), parent=lead)
        box("Top socket", (0, 0, .003), (.326, .153, .013), .006, recess, self.cap)
        box("Top insert", (0, 0, .011), (.236, .091, .008), .003, pip, self.cap)
        box(name+" bezel", (X[i], -.447, -.066), (.68, .014, .071), .006, recess)
        box(name+" LED", (X[i], -.457, -.066), (.59, .009, .039), .003, led)
        if i in (1, 4):
            rim, self.rim = emitter(name+" perimeter", WELL)
            self.floor = link_object(name+" rim", pos=(0, 0, .026), parent=self.slot)
            for sign in (-1, 1):
                box("Rim X", (0, .308*sign, 0), (.906, .040, .016), .004, rim, self.floor)
                box("Rim Y", (.433*sign, 0, 0), (.040, .576, .016), .004, rim, self.floor)

    def indicators(self, s):
        i = self.i
        hit = clamp(s['scan']) * smootherstep(1-abs(X[i]-s['scan_x'])/1.26)
        color = blend(srgb_hex(IDLE), srgb_hex(SKY), hit)
        pip = color
        if i >= 5:
            color = blend(color, srgb_hex(LIGHT_GOLD), s['energy'])
            pip = blend(pip, srgb_hex(LIGHT_GOLD), s['parity_led'])
        if i in (1, 4):
            fault, onset, heal = ((ROSE, s['erase'], s['border']) if i == 1
                                  else (PINK, s['corrupt'], s['fix']))
            color = blend(color, srgb_hex(fault), onset)
            if heal:
                color = hue_blend(fault, GREEN, heal)
            pip = blend(color, srgb_hex(MINT), heal)
            pip = blend(pip, srgb_hex(IDLE), s['reset'])
            color = blend(color, srgb_hex(IDLE), s['reset'])
            # Keep the perimeter seated during reset. Fade its ink into the well.
            rim = hue_blend(ROSE, GREEN, heal) if i == 1 else srgb_hex(GREEN)
            amount = (s['bay'] if i == 1 else heal)*(1-s['reset'])
            self.rim.default_value = blend(srgb_hex(WELL), rim, amount)
            feature(self.floor, float(amount > 0.))
        self.led.default_value = color
        self.pip.default_value = pip


class Erasure:
    def __init__(self, shard, recess, ramp):
        self.shard, self.ramp = shard, ramp
        self.pieces = []
        fracture = stepped("Fracture", ERASED)[0]
        for signs in product((-1, 1), repeat=3):
            cuts = [((0, 0, 0), tuple(s if i == j else 0 for j in range(3)))
                    for i, s in enumerate(signs)]
            obj = box("D2 fragment", (0, 0, 0), (W, D, H), CUT, fracture, shard.slot, cuts)
            pivot = Vector(tuple(s*d/4 for s, d in zip(signs, (W, D, H))))
            obj.data.transform(Matrix.Translation(-pivot))
            self.pieces.append((obj, signs))
        rim = emitter("Missing outline", ROSE)[0]
        mark = emitter("Missing", ERASED[3])[0]
        self.flag = link_object("Missing bay", parent=shard.slot)
        box("D2 perimeter", (0, 0, 0), (.797, .038, .891), .018, rim, self.flag)
        box("Vacant", (0, -.018, 0), (.738, .017, .828), .008, recess, self.flag)
        for sign in (-1, 1):
            arm = box("Cross", (0, -.039, 0), (.092, .028, .473), .01, mark, self.flag)
            arm.rotation_euler.y = sign*math.pi/4

    def update(self, f, s):
        m = self.shard
        intact = f < 62
        height = s['d2_height']
        feature(m.body, 1. if height > 0 else 0.)
        m.body.scale.z = max(height, .0001)
        m.body.location.z = s['lift'] if intact else 0.
        m.label.location.z = m.body.location.z + (H/2+.025)*height
        feature(m.label, s['d2_label'])
        m.cap.location.z = m.body.location.z + H*height
        feature(m.cap, s['d2_label'] if intact else float(height > 0.))
        colors = palette(DATA, ERASED, s['erase']) if intact else reset_palette(s['reset'])
        set_ramp(self.ramp, colors)
        for piece, signs in self.pieces:
            pos, angles, size = fragment_pose(signs, s['debris'])
            piece.hide_render = not 62 <= f < 86
            piece.location, piece.rotation_euler = pos, angles
            piece.scale = (max(size, .0001),)*3
        # Clear the rear octants before seating the marker in the empty bay.
        self.flag.location = s['vacancy_pos']
        feature(self.flag, s['vacancy'])


class Corruption:
    def __init__(self, shard, white, ramp):
        self.shard, self.ramp = shard, ramp
        bolt = emitter("Bit rot", "#fde047")[0]
        # A serrated diagonal inlay below the lettering follows the split.
        outline = ((-.425, .103), (-.075, .094), (-.128, .025), (.174, .031),
                   (.103, -.035), (.447, -.101), (.028, -.113), (.073, -.054),
                   (-.241, -.059), (-.182, .014))
        self.bolt = prism("Fault line", outline, .02, (0, -D/2-.012, .243), bolt, shard.slot)
        badge = emitter("Warning", ROSE)[0]
        self.warning = link_object("Warning badge", parent=shard.slot)
        prism("Warning", TRIANGLE, BADGE_DEPTH, (0, 0, 0), badge, self.warning)
        box("Stroke", (0, -.028, .009), (.034, .014, .094), .004, white, self.warning)
        box("Dot", (0, -.028, -.072), (.035, .014, .033), .004, white, self.warning)

    def update(self, s):
        m = self.shard
        split = s['shear'] >= SPLIT_AT
        m.solid.hide_render = split
        m.upper.hide_render = m.lower.hide_render = not split
        m.upper.location.x = m.face.location.x = s['crown_x']
        m.lower.location.x = -.045*s['shear']
        # Slide along the cut until the bolt opens. An exposed cut face
        # would otherwise catch the brightest band at very small shears.
        m.lower.location.z = H/2 + .23*(m.upper.location.x-m.lower.location.x)*(1-s['crack'])
        feature(self.bolt, s['crack'])
        self.warning.location = badge_center(s['warning'])
        feature(self.warning, s['warning'])
        set_ramp(self.ramp, d5_palette(s))


class Scanner:
    def __init__(self, gold):
        edge, self.edge = emitter("Reader", SKY)
        ice, self.trim = emitter("Trim", ICE)
        self.frame = link_object("Scan gate")
        self.strokes = []
        for mat, y, width in ((edge, 0., .041), (ice, -.023, .013)):
            for sign in (-1, 1):
                rail = box("Reader rail", (.516*sign, y, .704), (width, .016, 1.358),
                           .004, mat, self.frame)
                self.strokes.append((rail, 0))
            top = box("Reader crown", (0, y-.001, 1.383), (1.032+width, .016, width),
                      .004, mat, self.frame)
            self.strokes.append((top, 2))
        self.brackets = []
        for a, b in product((-1, 1), repeat=2):
            corner = link_object("Locate D5", pos=(X[4]+.455*a, -.395, .512+.528*b))
            box("Lock X", (-.092*a, 0, 0), (.226, .026, .042), .006, gold, corner)
            box("Lock Z", (0, .001, -.081*b), (.042, .026, .185), .006, gold, corner)
            self.brackets.append(corner)

    def update(self, s):
        x = s['scan_x']
        # Offset the foreground frame along the sightline at either end of the rack.
        self.frame.location = (mix(x, CAMERA[0], -.37/CAMERA[1]), -.37, 0.)
        self.edge.default_value = srgb_hex(GOLD if s['verify'] else SKY)
        self.trim.default_value = srgb_hex(SKY if s['verify'] else ICE)
        # Raise the verification gate over the warning without moving its feet.
        extra = .085 if s['verify'] else 0.
        for rail, axis in self.strokes:
            rail.hide_render = s['scan'] <= 0
            rail.scale[axis] = max(.0001, s['scan'])
            if axis == 0:
                rail.location.z = .704 + extra/2
                rail.scale.z = 1 + extra/1.358
            else:
                rail.location.z = 1.383 + extra
        for corner in self.brackets:
            feature(corner, s['lock'])


def rectangular_profile():
    data = bpy.data.curves.new("Ribbon profile", type='CURVE')
    data.dimensions = '2D'
    data.fill_mode = 'NONE'
    spline = data.splines.new('POLY')
    spline.points.add(3)
    for p, (u, v) in zip(spline.points, ((1, 1), (-1, 1), (-1, -1), (1, -1))):
        p.co = (u*RIBBON_HALF, v*RIBBON_HALF, 0., 1.)
    spline.use_cyclic_u = True
    obj = link_object("Section", data)
    obj.hide_render = True
    return obj


def pulse(white, mint):
    # Elongate the octahedron along its local +X travel axis.
    mesh = bpy.data.meshes.new("Pulse")
    r = DIAMOND
    mesh.from_pydata([(1.9*r, 0, 0), (0, r, 0), (-1.5*r, 0, 0), (0, -r, 0),
                      (0, 0, r), (0, 0, -r)], [],
                     [(i, (i+1)%4, 4) for i in range(4)] +
                     [((i+1)%4, i, 5) for i in range(4)])
    obj = link_object("Pulse", mesh, material=white)
    mesh.materials.append(mint)
    for face in mesh.polygons:
        face.material_index = int(face.index >= 4)
        face.use_smooth = False
    mesh.update()
    obj.rotation_mode = 'QUATERNION'
    return obj


def arrival_ring(green, mint):
    """Low annular lip and mint center seated on the receiving cap."""
    root = link_object("Arrival")
    bm = bmesh.new()
    angles = [i*math.tau/24 for i in range(24)]
    loops = [[bm.verts.new((r*cos(a), r*sin(a), z)) for a in angles]
             for r, z in ((.106, 0), (.106, .032), (.055, .032), (.055, 0))]
    for side, (outer, inner) in enumerate(zip(loops, loops[1:]+loops[:1])):
        for i in range(len(angles)):
            face = bm.faces.new((outer[i-1], outer[i], inner[i], inner[i-1]))
            face.material_index = int(side == 1)
    lip = mesh_object("Arrival ring", bm, (0, 0, 0), green, root)
    lip.data.materials.append(mint)
    return root


class Ribbon:
    def __init__(self, arch, profile, white, mint, green):
        self.arch = arch
        path = bpy.data.curves.new(arch.name, type='CURVE')
        path.dimensions = '3D'
        path.resolution_u = 128
        path.render_resolution_u = 128
        path.twist_mode = 'MINIMUM'
        path.bevel_mode = 'OBJECT'
        path.bevel_object = profile
        path.use_fill_caps = True
        path.bevel_factor_mapping_start = path.bevel_factor_mapping_end = 'RESOLUTION'
        spline = path.splines.new('BEZIER')
        spline.bezier_points.add(1)
        spline.use_smooth = False
        a, b = spline.bezier_points
        for p in (a, b):
            p.handle_left_type = p.handle_right_type = 'FREE'
            p.radius = 1.
        mat = stepped(arch.name, (GOLD, LIGHT_GOLD, GREEN), (0., .40, .54), arch)[0]
        self.obj = link_object(arch.name, path, material=mat)
        self.beads = [pulse(white, mint) for _ in range(2)]
        self.arrival = arrival_ring(green, mint)

    def update(self, s):
        a, b = s['arc_start'], s['arc_end']
        self.obj.hide_render = b <= a
        path = self.obj.data
        controls = self.arch.frame_controls(s)
        start, h1, h2, end = controls
        source, target = path.splines[0].bezier_points
        source.co, target.co = start, end
        source.handle_left, source.handle_right = start, h1
        target.handle_left, target.handle_right = h2, end
        path.bevel_factor_start, path.bevel_factor_end = a, b
        self.arrival.location = end
        feature(self.arrival, s['arrival'])
        for bead, t in zip(self.beads, s['pulses']):
            feature(bead, smootherstep(min(t-a, b-t)/.09))
            point, tangent = point_and_tangent(controls, t)
            # A slight offset along the camera ray keeps the facets legible
            # while leaving their projected centers exactly on the spline.
            bead.location = blend(point, CAMERA, .0023)
            bead.rotation_quaternion = Vector(tangent).to_track_quat('X', 'Z')


class Stage:
    def __init__(self):
        white, mint, sky, gold, recess = [
            emitter(color, color)[0] for color in ("#ffffff", MINT, SKY, GOLD, WELL)]
        metal = stepped("Titanium", TITANIUM)[0]
        blue = stepped("Data", DATA)[0]
        amber, self.parity = stepped("Parity", PARITY)
        d2, ramp2 = stepped("D2", DATA)
        d5, ramp5 = stepped("D5", DATA)
        font = bpy.data.fonts.load(BOLD)
        self.status = make_rack(metal, recess, sky, gold)
        materials = (blue, d2, blue, blue, d5, amber, amber, amber)
        self.modules = [Module(i, mat, font, white, recess) for i, mat in enumerate(materials)]
        self.erasure = Erasure(self.modules[1], recess, ramp2)
        self.corruption = Corruption(self.modules[4], white, ramp5)
        self.scanner = Scanner(gold)
        self.profile = rectangular_profile()
        green = emitter("Arrival green", HEALED[1])[0]
        self.paths = [Ribbon(arch, self.profile, white, mint, green) for arch in ARCHES]

    def update_scene(self, f):
        s = get_hud_state(f)
        for m in self.modules:
            m.indicators(s)
        self.erasure.update(f, s)
        self.corruption.update(s)
        self.scanner.update(s)
        self.profile.scale = (max(.0001, s['arc_width']),)*3
        for path in self.paths:
            path.update(s)
        self.parity.elements[3].color = blend(srgb_hex(GOLD), srgb_hex(LIGHT_GOLD), s['energy'])
        strip = blend(srgb_hex(IDLE), srgb_hex(ROSE), s['erase'])
        strip = blend(strip, srgb_hex(GOLD), ease(f, 126, 136))
        strip = blend(strip, srgb_hex(GREEN), ease(f, 152, 183))
        self.status.default_value = blend(strip, srgb_hex(IDLE), s['reset'])


def main(argv):
    args = parse_args(argv)
    if bpy is None:
        raise SystemExit("Run the renderer inside Blender with options after --")
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    scene = configure(args)
    stage = Stage()
    for f in args.frames:
        stage.update_scene(f)
        bpy.context.view_layer.update()
        scene.render.filepath = os.path.join(output_dir, f"frame_{f:04d}.png")
        if 'FINISHED' not in bpy.ops.render.render(write_still=True):
            raise RuntimeError(f"Render failed on frame {f}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else
         ([] if bpy is not None else sys.argv[1:]))
