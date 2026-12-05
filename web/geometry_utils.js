export function unitVectorNormDeviation(vec3Array, stride = 4) {
  const nVec = Math.floor(vec3Array.length / 3);
  if (nVec === 0) return Infinity;
  let sumDev = 0.0;
  let count = 0;
  const step = Math.max(1, stride | 0);
  for (let i = 0; i < nVec; i += step) {
    const x = vec3Array[3 * i];
    const y = vec3Array[3 * i + 1];
    const z = vec3Array[3 * i + 2];
    const norm = Math.hypot(x, y, z);
    if (!Number.isFinite(norm)) return Infinity;
    sumDev += Math.abs(norm - 1.0);
    count++;
  }
  return count > 0 ? sumDev / count : Infinity;
}

export function disambiguateMoGe2Outputs(arrays, H = 480, W = 640) {
  const nPix = H * W;
  const vec3Idx = [];
  let idxMask = -1;
  let idxScalar = -1;
  for (let i = 0; i < arrays.length; i++) {
    const len = arrays[i] ? arrays[i].length : 0;
    if (len === nPix * 3) vec3Idx.push(i);
    else if (len === nPix) idxMask = i;
    else if (len === 1) idxScalar = i;
  }
  if (vec3Idx.length !== 2 || idxMask < 0) {
    throw new Error(`Unexpected moge2 output lengths: ${arrays.map((a) => (a ? a.length : 0)).join(",")}`);
  }
  if (idxScalar < 0) {
    throw new Error(`Missing metric_scale scalar in moge2 outputs: ${arrays.map((a) => (a ? a.length : 0)).join(",")}`);
  }
  const dev0 = unitVectorNormDeviation(arrays[vec3Idx[0]], 4);
  const dev1 = unitVectorNormDeviation(arrays[vec3Idx[1]], 4);
  const idxNrm = dev0 <= dev1 ? vec3Idx[0] : vec3Idx[1];
  const idxPts = dev0 <= dev1 ? vec3Idx[1] : vec3Idx[0];
  const normalDev = Math.min(dev0, dev1);
  const pointsDev = Math.max(dev0, dev1);
  if (!(normalDev < 0.05 && pointsDev > 0.05)) {
    throw new Error(`Failed to disambiguate moge2 normal vs coord: normalDev=${normalDev.toFixed(5)}, coordDev=${pointsDev.toFixed(5)}`);
  }
  return {
    idxPts,
    idxNrm,
    idxMask,
    idxScale: idxScalar,
    normalDev,
    pointsDev,
  };
}

export function splitSolv3rDepthAndConf(depthAndConf, H = 378, W = 504) {
  const nPix = H * W;
  if (!depthAndConf || depthAndConf.length < nPix * 2) {
    throw new Error(`depthAndConf length invalid: expected >= ${nPix * 2}, got ${depthAndConf ? depthAndConf.length : 0}`);
  }
  const depth = new Float32Array(nPix);
  const conf = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) {
    depth[i] = depthAndConf[2 * i];
    conf[i] = depthAndConf[2 * i + 1];
  }
  return { depth, conf };
}

export function buildPointCloudPlyBinary(positions, colors) {
  if (!positions || !colors || positions.length !== colors.length || positions.length % 3 !== 0) {
    throw new Error("positions and colors must be matching non-empty XYZ/RGB Float32Arrays");
  }
  const nPts = positions.length / 3;
  const header = [
    "ply",
    "format binary_little_endian 1.0",
    `element vertex ${nPts}`,
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "end_header\n",
  ].join("\n");
  const headerBytes = new TextEncoder().encode(header);
  const strideBytes = 15; // 3x float32 (12B) + 3x uint8 (3B)
  const out = new Uint8Array(headerBytes.byteLength + nPts * strideBytes);
  out.set(headerBytes, 0);
  const dv = new DataView(out.buffer, headerBytes.byteLength);
  for (let i = 0; i < nPts; i++) {
    const pOff = 3 * i;
    const bOff = i * strideBytes;
    dv.setFloat32(bOff, positions[pOff], true);
    dv.setFloat32(bOff + 4, positions[pOff + 1], true);
    dv.setFloat32(bOff + 8, positions[pOff + 2], true);
    out[headerBytes.byteLength + bOff + 12] = Math.max(0, Math.min(255, Math.round(colors[pOff] * 255)));
    out[headerBytes.byteLength + bOff + 13] = Math.max(0, Math.min(255, Math.round(colors[pOff + 1] * 255)));
    out[headerBytes.byteLength + bOff + 14] = Math.max(0, Math.min(255, Math.round(colors[pOff + 2] * 255)));
  }
  return out;
}

/**
 * Sample bilinear displacement from the Stage C smooth control grid.
 */
export function sampleGridWarp(smoothD, gh, gw, u, v) {
  const gx = Math.max(0, Math.min(gw - 1.0001, u * (gw - 1)));
  const gy = Math.max(0, Math.min(gh - 1.0001, v * (gh - 1)));
  const x0 = Math.floor(gx), y0 = Math.floor(gy);
  const x1 = Math.min(gw - 1, x0 + 1), y1 = Math.min(gh - 1, y0 + 1);
  const fx = gx - x0, fy = gy - y0;
  const w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
  const i00 = 3 * (y0 * gw + x0), i01 = 3 * (y0 * gw + x1);
  const i10 = 3 * (y1 * gw + x0), i11 = 3 * (y1 * gw + x1);
  return [
    w00 * smoothD[i00] + w01 * smoothD[i01] + w10 * smoothD[i10] + w11 * smoothD[i11],
    w00 * smoothD[i00 + 1] + w01 * smoothD[i01 + 1] + w10 * smoothD[i10 + 1] + w11 * smoothD[i11 + 1],
    w00 * smoothD[i00 + 2] + w01 * smoothD[i01 + 2] + w10 * smoothD[i10 + 2] + w11 * smoothD[i11 + 2],
  ];
}

function medianNumberArray(arr) {
  if (!arr.length) return 0.5;
  const sorted = Float64Array.from(arr).sort();
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function dist3(ax, ay, az, bx, by, bz) {
  return Math.hypot(ax - bx, ay - by, az - bz);
}

/**
 * Triangulate an aligned camera-space (H x W) metric depth grid into a UV-mapped mesh
 * with 6-edge quad discontinuity pruning and camera-oriented smooth vertex normals.
 */
export function triangulateAlignedDepthGrid(viewGrid, opts = {}) {
  const { H, W, ptsGridGltf, validMask, depthSafe, transform = {}, name = "view_0" } = viewGrid;
  const {
    meshStride = 2,
    minJumpM = 0.020,
    relJumpBase = 0.032,
    relJumpPerStride = 0.005,
    maxRadiusM = null,
  } = opts;
  const stride = Math.max(1, meshStride | 0);
  const sTot = Number.isFinite(transform.sTot) ? transform.sTot : 1.0;
  const Rtot = transform.Rtot || [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const tTot = transform.tTot || [0, 0, 0];
  const smoothD = transform.smoothD || null;
  const gh = transform.gh || 18;
  const gw = transform.gw || 24;

  const ghS = Math.ceil(H / stride);
  const gwS = Math.ceil(W / stride);
  const gridN = ghS * gwS;

  const gridPos = new Float32Array(gridN * 3);
  const gridUv = new Float32Array(gridN * 2);
  const gridOk = new Uint8Array(gridN);
  const validDepths = [];

  for (let r = 0; r < ghS; r++) {
    const y = r * stride;
    const v = H > 1 ? y / (H - 1) : 0.0;
    for (let c = 0; c < gwS; c++) {
      const x = c * stride;
      const u = W > 1 ? x / (W - 1) : 0.0;
      const srcIdx = y * W + x;
      const gIdx = r * gwS + c;
      gridUv[2 * gIdx] = u;
      gridUv[2 * gIdx + 1] = v;

      if (!validMask[srcIdx]) continue;
      const d = depthSafe ? depthSafe[srcIdx] : -ptsGridGltf[3 * srcIdx + 2];
      if (!Number.isFinite(d) || d <= 0) continue;

      const px = ptsGridGltf[3 * srcIdx];
      const py = ptsGridGltf[3 * srcIdx + 1];
      const pz = ptsGridGltf[3 * srcIdx + 2];
      if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;

      let wx = sTot * (Rtot[0][0] * px + Rtot[0][1] * py + Rtot[0][2] * pz) + tTot[0];
      let wy = sTot * (Rtot[1][0] * px + Rtot[1][1] * py + Rtot[1][2] * pz) + tTot[1];
      let wz = sTot * (Rtot[2][0] * px + Rtot[2][1] * py + Rtot[2][2] * pz) + tTot[2];
      if (smoothD) {
        const [dx, dy, dz] = sampleGridWarp(smoothD, gh, gw, u, v);
        wx += dx;
        wy += dy;
        wz += dz;
      }
      if (!Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) continue;
      if (maxRadiusM !== null && Math.hypot(wx, wy, wz) > maxRadiusM) continue;

      gridPos[3 * gIdx] = wx;
      gridPos[3 * gIdx + 1] = wy;
      gridPos[3 * gIdx + 2] = wz;
      gridOk[gIdx] = 1;
      validDepths.push(d);
    }
  }

  const medD = medianNumberArray(validDepths);
  const scaledMedD = medD * Math.abs(sTot);
  const jumpMaxM = Math.max(minJumpM, (relJumpBase + relJumpPerStride * stride) * scaledMedD);

  const rawTris = [];
  const usedFlags = new Uint8Array(gridN);

  for (let r = 0; r < ghS - 1; r++) {
    for (let c = 0; c < gwS - 1; c++) {
      const i00 = r * gwS + c;
      const i01 = i00 + 1;
      const i10 = i00 + gwS;
      const i11 = i10 + 1;
      if (!(gridOk[i00] && gridOk[i01] && gridOk[i10] && gridOk[i11])) continue;

      const x00 = gridPos[3 * i00], y00 = gridPos[3 * i00 + 1], z00 = gridPos[3 * i00 + 2];
      const x01 = gridPos[3 * i01], y01 = gridPos[3 * i01 + 1], z01 = gridPos[3 * i01 + 2];
      const x10 = gridPos[3 * i10], y10 = gridPos[3 * i10 + 1], z10 = gridPos[3 * i10 + 2];
      const x11 = gridPos[3 * i11], y11 = gridPos[3 * i11 + 1], z11 = gridPos[3 * i11 + 2];

      const eTop = dist3(x01, y01, z01, x00, y00, z00);
      const eBot = dist3(x11, y11, z11, x10, y10, z10);
      const eLef = dist3(x10, y10, z10, x00, y00, z00);
      const eRig = dist3(x11, y11, z11, x01, y01, z01);
      const eDia1 = dist3(x11, y11, z11, x00, y00, z00);
      const eDia2 = dist3(x10, y10, z10, x01, y01, z01);
      const maxEdge = Math.max(eTop, eBot, eLef, eRig, eDia1, eDia2);
      if (!(maxEdge > 1e-7 && maxEdge <= jumpMaxM)) continue;

      rawTris.push(i00, i10, i01, i01, i10, i11);
      usedFlags[i00] = 1;
      usedFlags[i01] = 1;
      usedFlags[i10] = 1;
      usedFlags[i11] = 1;
    }
  }

  const remap = new Int32Array(gridN).fill(-1);
  let vertexCount = 0;
  for (let i = 0; i < gridN; i++) {
    if (usedFlags[i]) remap[i] = vertexCount++;
  }

  const triangleCount = rawTris.length / 3;
  const positions = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const normals = new Float32Array(vertexCount * 3);
  const indices = vertexCount <= 65534 ? new Uint16Array(rawTris.length) : new Uint32Array(rawTris.length);

  for (let i = 0; i < gridN; i++) {
    const v = remap[i];
    if (v < 0) continue;
    positions[3 * v] = gridPos[3 * i];
    positions[3 * v + 1] = gridPos[3 * i + 1];
    positions[3 * v + 2] = gridPos[3 * i + 2];
    uvs[2 * v] = gridUv[2 * i];
    uvs[2 * v + 1] = gridUv[2 * i + 1];
  }

  const nAccum = new Float64Array(vertexCount * 3);
  for (let t = 0; t < rawTris.length; t += 3) {
    const a = remap[rawTris[t]];
    const b = remap[rawTris[t + 1]];
    const c = remap[rawTris[t + 2]];
    indices[t] = a;
    indices[t + 1] = b;
    indices[t + 2] = c;

    const abx = positions[3 * b] - positions[3 * a];
    const aby = positions[3 * b + 1] - positions[3 * a + 1];
    const abz = positions[3 * b + 2] - positions[3 * a + 2];
    const acx = positions[3 * c] - positions[3 * a];
    const acy = positions[3 * c + 1] - positions[3 * a + 1];
    const acz = positions[3 * c + 2] - positions[3 * a + 2];

    const fx = aby * acz - abz * acy;
    const fy = abz * acx - abx * acz;
    const fz = abx * acy - aby * acx;
    for (const vIdx of [a, b, c]) {
      nAccum[3 * vIdx] += fx;
      nAccum[3 * vIdx + 1] += fy;
      nAccum[3 * vIdx + 2] += fz;
    }
  }

  for (let v = 0; v < vertexCount; v++) {
    let nx = nAccum[3 * v], ny = nAccum[3 * v + 1], nz = nAccum[3 * v + 2];
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-8) {
      nx /= nLen; ny /= nLen; nz /= nLen;
    } else {
      nx = 0; ny = 1; nz = 0;
    }
    const toCamX = tTot[0] - positions[3 * v];
    const toCamY = tTot[1] - positions[3 * v + 1];
    const toCamZ = tTot[2] - positions[3 * v + 2];
    if (nx * toCamX + ny * toCamY + nz * toCamZ < 0) {
      nx = -nx; ny = -ny; nz = -nz;
    }
    normals[3 * v] = nx;
    normals[3 * v + 1] = ny;
    normals[3 * v + 2] = nz;
  }

  return { name, positions, normals, uvs, indices, vertexCount, triangleCount, jumpMaxM };
}

function computeVecBounds(arr, dims) {
  const min = new Array(dims).fill(Infinity);
  const max = new Array(dims).fill(-Infinity);
  for (let i = 0; i < arr.length; i += dims) {
    for (let d = 0; d < dims; d++) {
      const val = arr[i + d];
      if (val < min[d]) min[d] = val;
      if (val > max[d]) max[d] = val;
    }
  }
  return { min, max };
}

/**
 * Pack one or more UV-textured view meshes into a compliant binary glTF 2.0 (.glb) buffer.
 */
export function buildTexturedMultiViewGlbBinary(viewMeshes, opts = {}) {
  const {
    nodeName = "Solv3rMoGe2MergedMesh",
    generator = "solv3r-moge2-webgpu-v2.1.0",
  } = opts;
  const validViews = (viewMeshes || []).filter(
    (vm) => vm && vm.positions?.length > 0 && vm.indices?.length > 0 && vm.imageBytes?.byteLength > 0
  );
  if (!validViews.length) {
    throw new Error("buildTexturedMultiViewGlbBinary requires at least one non-empty textured view mesh");
  }

  const pad4 = (n) => (n + 3) & ~3;
  const binChunks = [];
  let binCursor = 0;
  const bufferViews = [];
  const accessors = [];
  const images = [];
  const textures = [];
  const materials = [];
  const primitives = [];

  const pushBytes = (uint8, target) => {
    const bv = { buffer: 0, byteOffset: binCursor, byteLength: uint8.byteLength };
    if (target !== undefined && target !== null) bv.target = target;
    const bvIdx = bufferViews.length;
    bufferViews.push(bv);
    const paddedLen = pad4(uint8.byteLength);
    binChunks.push({ bytes: uint8, offset: binCursor });
    binCursor += paddedLen;
    return bvIdx;
  };

  for (let k = 0; k < validViews.length; k++) {
    const vm = validViews[k];
    const vCount = vm.positions.length / 3;
    if (!vm.normals || vm.normals.length !== vCount * 3 || !vm.uvs || vm.uvs.length !== vCount * 2) {
      throw new Error(`View ${k} normals or uvs length mismatch`);
    }
    const posBytes = new Uint8Array(vm.positions.buffer, vm.positions.byteOffset, vm.positions.byteLength);
    const nrmBytes = new Uint8Array(vm.normals.buffer, vm.normals.byteOffset, vm.normals.byteLength);
    const uvBytes = new Uint8Array(vm.uvs.buffer, vm.uvs.byteOffset, vm.uvs.byteLength);
    const idxBytes = new Uint8Array(vm.indices.buffer, vm.indices.byteOffset, vm.indices.byteLength);
    const imgBytes = vm.imageBytes instanceof Uint8Array
      ? vm.imageBytes
      : new Uint8Array(vm.imageBytes);
    const isU16 = vm.indices instanceof Uint16Array;

    const bvPos = pushBytes(posBytes, 34962);
    const bvNrm = pushBytes(nrmBytes, 34962);
    const bvUv = pushBytes(uvBytes, 34962);
    const bvIdx = pushBytes(idxBytes, 34963);
    const bvImg = pushBytes(imgBytes, null);

    const posBounds = computeVecBounds(vm.positions, 3);
    const uvBounds = computeVecBounds(vm.uvs, 2);

    const accPos = accessors.length;
    accessors.push({
      bufferView: bvPos,
      componentType: 5126,
      count: vCount,
      type: "VEC3",
      min: posBounds.min,
      max: posBounds.max,
    });
    const accNrm = accessors.length;
    accessors.push({ bufferView: bvNrm, componentType: 5126, count: vCount, type: "VEC3" });
    const accUv = accessors.length;
    accessors.push({
      bufferView: bvUv,
      componentType: 5126,
      count: vCount,
      type: "VEC2",
      min: uvBounds.min,
      max: uvBounds.max,
    });
    const accIdx = accessors.length;
    accessors.push({
      bufferView: bvIdx,
      componentType: isU16 ? 5123 : 5125,
      count: vm.indices.length,
      type: "SCALAR",
    });

    const viewLabel = vm.name || `view_${k}_rgb`;
    images.push({ bufferView: bvImg, mimeType: vm.mimeType || "image/jpeg", name: viewLabel });
    textures.push({ sampler: 0, source: k });
    materials.push({
      name: viewLabel,
      pbrMetallicRoughness: {
        baseColorTexture: { index: k },
        baseColorFactor: [1.0, 1.0, 1.0, 1.0],
        metallicFactor: 0.0,
        roughnessFactor: 0.92,
      },
      doubleSided: true,
    });
    primitives.push({
      attributes: { POSITION: accPos, NORMAL: accNrm, TEXCOORD_0: accUv },
      indices: accIdx,
      material: k,
      mode: 4,
    });
  }

  const gltf = {
    asset: { version: "2.0", generator },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: nodeName, mesh: 0 }],
    meshes: [{ name: nodeName, primitives }],
    samplers: [{ magFilter: 9729, minFilter: 9987, wrapS: 33071, wrapT: 33071 }],
    images,
    textures,
    materials,
    buffers: [{ byteLength: binCursor }],
    bufferViews,
    accessors,
  };

  const jsonRaw = new TextEncoder().encode(JSON.stringify(gltf));
  const jsonPaddedLen = pad4(jsonRaw.byteLength);
  const totalLen = 12 + 8 + jsonPaddedLen + 8 + binCursor;

  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546C67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);

  dv.setUint32(12, jsonPaddedLen, true);
  dv.setUint32(16, 0x4E4F534A, true);
  out.set(jsonRaw, 20);
  out.fill(0x20, 20 + jsonRaw.byteLength, 20 + jsonPaddedLen);

  const binHdrOff = 20 + jsonPaddedLen;
  dv.setUint32(binHdrOff, binCursor, true);
  dv.setUint32(binHdrOff + 4, 0x004E4942, true);
  const binStart = binHdrOff + 8;
  for (const ch of binChunks) {
    out.set(ch.bytes, binStart + ch.offset);
  }
  return out;
}
