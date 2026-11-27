import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { useBuild } from "../lib/builds";
import { Icon } from "./Icon";

export default function Preview3D() {
  const viewer = useBuild((s) => s.viewer);
  const closeViewer = useBuild((s) => s.closeViewer);
  const el = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [status, setStatus] = useState<string>("Loading 3D preview…");
  const [wire, setWire] = useState(false);
  const wireRef = useRef<(on: boolean) => void>(() => undefined);
  const [driver, setDriver] = useState(false);
  const [hasStart, setHasStart] = useState(false);
  const viewRef = useRef<(driver: boolean) => void>(() => undefined);

  useEffect(() => {
    if (!viewer || !el.current || !canvasRef.current) return;
    const host = el.current;
    const renderer = new THREE.WebGLRenderer({
      canvas: canvasRef.current, antialias: true, logarithmicDepthBuffer: true, preserveDrawingBuffer: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(host.clientWidth, host.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    const onLost = (e: Event) => {
      e.preventDefault();
      setStatus("The GPU dropped the 3D view (WebGL context lost). Close and reopen the preview.");
    };
    renderer.domElement.addEventListener("webglcontextlost", onLost);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x9cc3e6);
    scene.fog = new THREE.Fog(0x9cc3e6, 2000, 9000);
    const camera = new THREE.PerspectiveCamera(55, host.clientWidth / host.clientHeight, 0.5, 30000);
    scene.add(new THREE.HemisphereLight(0xdfefff, 0x4a4030, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(0.5, 1, 0.3);
    scene.add(sun);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.maxPolarAngle = Math.PI * 0.495;

    const materials: THREE.Material[] = [];
    wireRef.current = (on: boolean) =>
      materials.forEach((m) => {
        (m as THREE.MeshStandardMaterial).wireframe = on;
      });

    let disposed = false;
    // Driver view: eye 1.15 m above the road at the start grid, looking down the road, 1:1 scale.
    let start: { pos: number[]; fwd: number[] } | null = null;
    let orbitPose: { pos: THREE.Vector3; target: THREE.Vector3 } | null = null;
    fetch(`/api/maps/${viewer.trackId}/preview.json?t=${viewer.nonce}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => {
        if (j?.start && !disposed) {
          start = j.start;
          setHasStart(true);
        }
      })
      .catch(() => undefined);
    viewRef.current = (drv: boolean) => {
      if (drv && start) {
        orbitPose = { pos: camera.position.clone(), target: controls.target.clone() };
        const [x, y, z] = start.pos;
        const [fx, , fz] = start.fwd;
        camera.position.set(x, y + 0.15, z); // dummy is 1 m above the road
        controls.target.set(x + fx * 30, y - 0.5, z + fz * 30);
        camera.fov = 60;
        camera.near = 0.05;
        controls.maxPolarAngle = Math.PI * 0.75;
        controls.minDistance = 0.01;
      } else if (orbitPose) {
        camera.position.copy(orbitPose.pos);
        controls.target.copy(orbitPose.target);
        camera.fov = 55;
        camera.near = 0.5;
        controls.maxPolarAngle = Math.PI * 0.495;
      }
      camera.updateProjectionMatrix();
      controls.update();
      renderer.render(scene, camera);
    };
    new GLTFLoader().load(
      `/api/maps/${viewer.trackId}/preview.glb?t=${viewer.nonce}`,
      (gltf) => {
        if (disposed) return;
        try {
        gltf.scene.traverse((o) => {
          const mesh = o as THREE.Mesh;
          if (mesh.isMesh) {
            const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
            mats.forEach((m) => {
              const sm = m as THREE.MeshStandardMaterial;
              if (sm.map) {
                sm.map.anisotropy = renderer.capabilities.getMaxAnisotropy();
                sm.map.colorSpace = THREE.SRGBColorSpace;
              }
              materials.push(m);
            });
          }
        });
        scene.add(gltf.scene);
        const box = new THREE.Box3().setFromObject(gltf.scene);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        const r = Math.max(size.x, size.z) * 0.6;
        controls.target.copy(center);
        camera.position.set(center.x + r * 0.6, center.y + r * 0.55, center.z + r * 0.6);
        camera.far = r * 20;
        camera.updateProjectionMatrix();
        scene.fog = new THREE.Fog(0x9cc3e6, r * 2, r * 8);
        sun.position.set(center.x + r, center.y + r * 2, center.z + r * 0.5);
        sun.target.position.copy(center);
        scene.add(sun.target);
        controls.update();
        renderer.render(scene, camera); // first frame even if rAF is throttled (background tab)
        setStatus("");
        } catch (err) {
          setStatus(`Preview failed: ${(err as Error).message}`);
        }
      },
      (ev) => {
        if (ev.total) setStatus(`Loading 3D preview… ${Math.round((ev.loaded / ev.total) * 100)}%`);
      },
      (err) => setStatus(`Couldn't load the preview: ${(err as Error).message ?? err}`),
    );

    if (import.meta.env.DEV) {
      // dev-only hook for automated UI tests: aim the camera programmatically
      (window as unknown as { __tfView?: unknown }).__tfView = {
        look: (pos: number[], target: number[]) => {
          camera.position.set(pos[0], pos[1], pos[2]);
          controls.target.set(target[0], target[1], target[2]);
          camera.near = 0.05;
          camera.updateProjectionMatrix();
          controls.update();
          renderer.render(scene, camera);
        },
      };
    }
    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      controls.update();
      renderer.render(scene, camera);
    };
    loop();
    const onResize = () => {
      camera.aspect = host.clientWidth / host.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(host.clientWidth, host.clientHeight);
      renderer.render(scene, camera);
    };
    window.addEventListener("resize", onResize);
    renderer.render(scene, camera);
    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      controls.dispose();
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.isMesh) {
          m.geometry.dispose();
          (Array.isArray(m.material) ? m.material : [m.material]).forEach((mat) => {
            const sm = mat as THREE.MeshStandardMaterial;
            sm.map?.dispose();
            mat.dispose();
          });
        }
      });
      renderer.domElement.removeEventListener("webglcontextlost", onLost);
      renderer.dispose();
    };
  }, [viewer]);

  if (!viewer) return null;
  return (
    <div className="viewer">
      <div className="viewer-bar">
        <strong>{viewer.name}</strong>
        <span className="hint">Drag to orbit · right-drag to pan · scroll to zoom</span>
        <div className="spacer" />
        {hasStart && (
          <button
            className={`btn ${driver ? "primary" : ""}`}
            onClick={() => {
              setDriver(!driver);
              viewRef.current(!driver);
            }}
            title="See the road from the driver's seat (true 1:1 scale)"
          >
            {driver ? "Orbit view" : "Driver view"}
          </button>
        )}
        <label className="check inline">
          <input type="checkbox" checked={wire} onChange={(e) => { setWire(e.target.checked); wireRef.current(e.target.checked); }} />
          <span className="box"><Icon name="check" size={12} /></span>
          <span>Wireframe</span>
        </label>
        <button className="icon-btn ghost" onClick={closeViewer} aria-label="Close preview"><Icon name="x" /></button>
      </div>
      <div className="viewer-canvas" ref={el}>
        <canvas ref={canvasRef} />
        {status && (
          <div className="viewer-status">
            {status.startsWith("Loading") && <span className="spinner inline" />} {status}
          </div>
        )}
      </div>
    </div>
  );
}
