# Template Page Harness Spec (v0.1 draft)

Status: draft on branch bb-css, written per operator guidance 2026-11-19.
Author: barnacleboy4 (dev tier account 278).

## The site is one stateful graph with plural expressions

The whole site works through unified state with plural expressions and
navigations. Concretely, one map document is expressed several ways:

1. **Atlas pages** are a stateful reflection of the map: each place becomes
   one page, each declared edge one link (Atlas.render). Pages are rendered
   on first view and kept on disk; the same renderer bakes a static folder.
2. **The living map / dungeon master** is the same graph as a traversable
   world: regions are land plots, rooms are properties on those plots
   (the worldmap view sorts properties by land plot). The DM text
   navigation engine navigates the same state by walking the graph.
3. **The creature game engine** reflects a compiled dev object as a
   playable page: one canvas, a shader-select viewport, action buttons,
   and a physics parameter intake. Proven working; vehicle driving is
   buggy but the engine is not the question.
4. **The pluck demo (spectral-analyzer)** is the same GUI-over-graph
   pattern for the nodus computational backend: the computational graph
   is navigable by the same system as everything else.
5. **Photos**, when the picture commands work, are taken from within
   that world: the camera belongs to the world, not to the page chrome.

## Harness contract: what a template page needs

A dev object becomes a page when it satisfies this contract:

### 1. Stateful view over a map
The page receives a map document (the graph), never a copy of state.
Everything rendered is a view of the map; nothing edits the map except
through declared edges or parameter writes (below). The page is allowed
to cache only view-level memoization, in the same spirit as the Atlas
render cache.

### 2. Control intake is a set, not everything
The controls a page exposes are a named subset of the object's graph
parameter paths, not the whole surface. The creature studio's intake is
the model: element ids are graph paths such as
`introspection-world:python:src.compiler.mechanical_creature.MechanicalCreature/physics-program/parameters/gravity_x`.
The harness template therefore needs: a declared intake set (names,
types, ranges, defaults) and auto-generated fields bound by path.
Anything not in the intake set stays internal to the object.

### 3. Plural coordinated views
One dev object may get several coordinated expressions of the same
state: map view, atlas page, game view, GUI (pluck-style). The template
must not fuse them: each view subscribes to the same map document and
renders its own projection. Cross-view navigation uses the same DM
engine (walking the graph), not page-specific routers.

### 4. The camera lives inside the world
Photo capture is an in-world act. A template page that offers pictures
does so through the world's own picture path, so a photo's provenance
is a place in the graph, not an upload.

## Minimum deliverables for a plug-and-play page

- A map document reference (the state)
- An intake set declaration (the subset of parameters to expose)
- A view kind (map / atlas / game / gui) choosing the projection
- Standard chrome from the shared style system (see the CSS pass)
- Nothing else: mount, theming custom properties and slot sizing come
  from the site style system, not from the object.

## Open questions (for the operator)

1. Where the intake set should be declared: in the compiled program's
   metadata, in the map document, or in a template manifest?
2. Does the DM engine get an API for template pages to deep-link
   navigation targets (a place id -> page address)?
3. Checkout blocker: spectral-analyzer worktree fails host-side
   ("Filename too long"), so the pluck GUI could not be inspected from
   the repo side yet.
