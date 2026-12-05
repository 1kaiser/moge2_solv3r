export function rawCoordAndDeltaToAffinePoints(rawCoord, deltaLogz = null, H = 480, W = 640) {
  const nPix = H * W;
  if (!rawCoord || rawCoord.length < nPix * 3) {
    throw new Error(`rawCoord length invalid: expected >= ${nPix * 3}, got ${rawCoord ? rawCoord.length : 0}`);
  }
  const pts = new Float32Array(nPix * 3);
  for (let i = 0; i < nPix; i++) {
    const base = 3 * i;
    const dLog = deltaLogz ? deltaLogz[i] : 0.0;
    const logZ = rawCoord[base + 2] + (Number.isFinite(dLog) ? dLog : 0.0);
    const z = Math.exp(Math.min(logZ, 15.0));
    pts[base] = rawCoord[base] * z;
    pts[base + 1] = rawCoord[base + 1] * z;
    pts[base + 2] = z;
  }
  return pts;
}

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

function disambiguateVec3PairAndMask(arrays, H, W, label) {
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
    throw new Error(`Unexpected ${label} output lengths: ${arrays.map((a) => (a ? a.length : 0)).join(",")}`);
  }
  const dev0 = unitVectorNormDeviation(arrays[vec3Idx[0]], 4);
  const dev1 = unitVectorNormDeviation(arrays[vec3Idx[1]], 4);
  const idxNrm = dev0 <= dev1 ? vec3Idx[0] : vec3Idx[1];
  const idxVec = dev0 <= dev1 ? vec3Idx[1] : vec3Idx[0];
  const normalDev = Math.min(dev0, dev1);
  const coordDev = Math.max(dev0, dev1);
  if (!(normalDev < 0.05 && coordDev > 0.05)) {
    throw new Error(`Failed to disambiguate ${label} normal vs coord: normalDev=${normalDev.toFixed(5)}, coordDev=${coordDev.toFixed(5)}`);
  }
  return { idxVec, idxNrm, idxMask, idxScalar, normalDev, coordDev };
}

export function disambiguateS3Outputs(arrays, H = 480, W = 640) {
  const res = disambiguateVec3PairAndMask(arrays, H, W, "s3");
  return {
    idxRc: res.idxVec,
    idxNrm: res.idxNrm,
    idxMask: res.idxMask,
    normalDev: res.normalDev,
    rawCoordDev: res.coordDev,
  };
}

export function disambiguateMoGe2Outputs(arrays, H = 480, W = 640) {
  const res = disambiguateVec3PairAndMask(arrays, H, W, "moge2");
  if (res.idxScalar < 0) {
    throw new Error(`Missing metric_scale scalar in moge2 outputs: ${arrays.map((a) => (a ? a.length : 0)).join(",")}`);
  }
  return {
    idxPts: res.idxVec,
    idxNrm: res.idxNrm,
    idxMask: res.idxMask,
    idxScale: res.idxScalar,
    normalDev: res.normalDev,
    pointsDev: res.coordDev,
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
