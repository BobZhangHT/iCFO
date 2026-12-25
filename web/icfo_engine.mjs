// Named ES imports for module consumers. The offline UI loads the classic script directly.
import * as engine from './icfo_engine.js';
const api = engine.default ?? globalThis.ICFOEngine;
export const {
  safetyEliminationTable, traceTrial, betaln, betainc, betaincc, nodes, logMasses, logOddsRatioJoint4, optimLogGamma,
  pavaIsotonic, selectMtdIcfo, selectMtdCfo, selectMtdBoin, ICFO, CFO, BOIN, iBOIN, iBOINR, mulberry32
} = api;
export default api;
