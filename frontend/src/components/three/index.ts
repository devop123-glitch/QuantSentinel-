// 3D scenes. Each scene is a separate, lazily loaded module with a 2D twin; Scene3DCard puts
// them in a card with a "2D / 3D" switch and the fallback rules.

import { lazy } from "react";

export { Scene3DCard, type SceneProps } from "./Scene3DCard";
export { default as NullCurve2D } from "./NullCurve2D";

/** Student's t densities from ν = 2 to the normal, with 5% rejection tails shaded. */
export const NullTerrain3D = lazy(() => import("./NullTerrain3D"));
