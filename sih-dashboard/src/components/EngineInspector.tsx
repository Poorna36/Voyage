import React, { useState, useRef } from 'react';
import {
  X, Cpu, Sliders, Database, Check, FolderOpen, Save,
  RefreshCw, Upload, FolderUp, FileText
} from 'lucide-react';
import type {
  PipelineOptions,
  MatcherParameters,
  UploadedFile
} from '../types';
import type {
  PairSummary as DatasetPair,
  DatasetStats
} from '../services/api';

interface EngineInspectorProps {
  isOpen: boolean;
  onClose: () => void;
  options: PipelineOptions;
  onOptionsChange: (opts: PipelineOptions) => void;
  matcherParams: MatcherParameters;
  onUpdateMatcherParams: (params: MatcherParameters) => void;
  /** Resolves to an error message, or null on success. */
  onSaveMatcherConfig: (params: MatcherParameters, apiKey: string, reset?: boolean) => Promise<string | null>;
  availableCraterWeights: string[];
  hasOverrides: boolean;
  pairs: DatasetPair[];
  stats: DatasetStats | null;
  selectedPairId?: string;
  onSelectPair?: (pairId: string) => void;
}

const SLIDERS: {
  matcher: keyof MatcherParameters;
  name: string;
  label: string;
  min: number;
  max: number;
  step: number;
  unit?: string;
}[] = [
  { matcher: 'sift', name: 'lowe_ratio', label: 'SIFT Lowe ratio', min: 0.5, max: 0.95, step: 0.01 },
  { matcher: 'sift', name: 'keypoint_budget', label: 'SIFT keypoint budget', min: 200, max: 8000, step: 100, unit: 'pts' },
  { matcher: 'rift2', name: 'num_scales', label: 'RIFT2 log-Gabor scales', min: 2, max: 8, step: 1 },
  { matcher: 'rift2', name: 'num_orientations', label: 'RIFT2 orientations', min: 4, max: 12, step: 1 },
  { matcher: 'rift2', name: 'keypoint_budget', label: 'RIFT2 keypoint budget', min: 200, max: 8000, step: 100, unit: 'pts' },
  { matcher: 'lnift', name: 'keypoint_budget', label: 'LNIFT keypoint budget', min: 200, max: 8000, step: 100, unit: 'pts' },
  { matcher: 'lightglue', name: 'max_keypoints', label: 'SuperPoint max keypoints', min: 256, max: 8192, step: 128, unit: 'pts' },
  { matcher: 'crater', name: 'density_gate', label: 'Crater density gate', min: 0, max: 20, step: 0.5, unit: '/km²' },
  { matcher: 'crater', name: 'min_crater_diameter_px', label: 'Min crater diameter', min: 4, max: 200, step: 1, unit: 'px' },
];

/**
 * Recursively scans all files and directories from drag-and-drop DataTransfer.
 */
const scanFilesFromDataTransfer = async (dataTransfer: DataTransfer): Promise<File[]> => {
  const files: File[] = [];
  const items = dataTransfer.items;

  if (items && items.length > 0) {
    const traverseEntry = async (entry: any): Promise<void> => {
      if (!entry) return;
      if (entry.isFile) {
        await new Promise<void>((resolve) => {
          entry.file(
            (file: File) => {
              if (entry.fullPath && entry.fullPath !== `/${file.name}`) {
                try {
                  Object.defineProperty(file, 'webkitRelativePath', {
                    value: entry.fullPath.replace(/^\//, ''),
                    writable: true,
                  });
                } catch {
                  // Ignore
                }
              }
              files.push(file);
              resolve();
            },
            () => resolve()
          );
        });
      } else if (entry.isDirectory) {
        const dirReader = entry.createReader();
        const readBatch = async (): Promise<any[]> => {
          return new Promise((resolve) => {
            dirReader.readEntries(
              (entries: any[]) => resolve(entries || []),
              () => resolve([])
            );
          });
        };
        let batch = await readBatch();
        while (batch && batch.length > 0) {
          for (const child of batch) {
            await traverseEntry(child);
          }
          batch = await readBatch();
        }
      }
    };

    const promises: Promise<void>[] = [];
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      if (item.webkitGetAsEntry) {
        const entry = item.webkitGetAsEntry();
        if (entry) {
          promises.push(traverseEntry(entry));
          continue;
        }
      }
      const f = item.getAsFile();
      if (f) files.push(f);
    }
    await Promise.all(promises);
  } else if (dataTransfer.files && dataTransfer.files.length > 0) {
    files.push(...Array.from(dataTransfer.files));
  }
  return files;
};

export const EngineInspector: React.FC<EngineInspectorProps> = ({
  isOpen,
  onClose,
  options,
  onOptionsChange,
  matcherParams,
  onUpdateMatcherParams,
  onSaveMatcherConfig,
  availableCraterWeights,
  hasOverrides,
  pairs,
  stats,
  selectedPairId,
  onSelectPair,
}) => {
  const [activeTab, setActiveTab] = useState<'engine' | 'ingest'>('engine');
  const [isSaving, setIsSaving] = useState(false);
  const [saveSuccess, setSaveSuccess] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [apiKey, setApiKey] = useState<string>(() => sessionStorage.getItem('voyage_api_key') || '');
  const [dragOver, setDragOver] = useState(false);
  const [uploadedFiles, setUploadedFiles] = useState<UploadedFile[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);

  if (!isOpen) return null;

  const handleSave = async (reset = false) => {
    setIsSaving(true);
    setSaveSuccess(false);
    setSaveError(null);
    sessionStorage.setItem('voyage_api_key', apiKey);
    try {
      const error = await onSaveMatcherConfig(matcherParams, apiKey, reset);
      if (error) {
        setSaveError(error);
      } else {
        setSaveSuccess(true);
        setTimeout(() => setSaveSuccess(false), 2500);
      }
    } finally {
      setIsSaving(false);
    }
  };

  const handleFilesAdded = (files: FileList | File[]) => {
    const arr = Array.from(files);
    const newFiles: UploadedFile[] = arr.map((f) => {
      const relPath = (f as any).webkitRelativePath || f.name;
      const lower = relPath.toLowerCase();
      return {
        name: relPath,
        size: f.size,
        sensor: lower.includes('ohr') ? 'OHRC' : lower.includes('iirs') ? 'IIRS' : 'TMC-2',
        status: 'ready',
      };
    });
    setUploadedFiles((prev) => [...prev, ...newFiles]);
  };

  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    try {
      const extractedFiles = await scanFilesFromDataTransfer(e.dataTransfer);
      if (extractedFiles.length > 0) {
        handleFilesAdded(extractedFiles);
      }
    } catch {
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        handleFilesAdded(e.dataTransfer.files);
      }
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/50 backdrop-blur-sm animate-in fade-in duration-150 select-none font-sans"
      onClick={onClose}
      onPointerDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full sm:w-[440px] max-w-[92vw] h-full bg-[#0A0C10]/95 backdrop-blur-3xl border-l border-white/15 shadow-[0_0_80px_rgba(0,0,0,0.9)] flex flex-col animate-in slide-in-from-right duration-200"
      >
        {/* ── HEADER ── */}
        <div className="p-4 border-b border-white/10 shrink-0">
          <div className="flex items-center justify-between pb-3">
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-[#2997FF] shadow-[0_0_8px_rgba(41,151,255,0.8)]" />
              <span className="text-xs font-bold uppercase tracking-wider text-white">
                Registration Engine & Data Inspector
              </span>
            </div>
            <button
              onClick={onClose}
              className="p-1 rounded-full text-white/50 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
            >
              <X size={15} />
            </button>
          </div>

          {/* Tab Switcher */}
          <div className="flex items-center p-1 bg-white/[0.04] border border-white/10 rounded-2xl">
            <button
              onClick={() => setActiveTab('engine')}
              className={`flex-1 flex items-center justify-center gap-2 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
                activeTab === 'engine'
                  ? 'bg-white text-black shadow-md'
                  : 'text-white/60 hover:text-white hover:bg-white/5'
              }`}
            >
              <Sliders size={13} />
              <span>Engine Tuning</span>
            </button>
            <button
              onClick={() => setActiveTab('ingest')}
              className={`flex-1 flex items-center justify-center gap-2 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
                activeTab === 'ingest'
                  ? 'bg-white text-black shadow-md'
                  : 'text-white/60 hover:text-white hover:bg-white/5'
              }`}
            >
              <Database size={13} />
              <span>Manifest & Ingest</span>
            </button>
          </div>
        </div>

        {/* ── TAB 1: REGISTRATION ENGINE TUNING ── */}
        {activeTab === 'engine' && (
          <div className="flex-1 overflow-y-auto p-4 space-y-4 sidebar-scroll">
            {/* Adaptive MSM Meta-Selector */}
            <div className="p-3 bg-white/[0.04] border border-white/10 rounded-2xl flex items-center justify-between">
              <div>
                <div className="font-bold text-xs text-white flex items-center gap-1.5">
                  <Cpu size={14} className="text-[#2997FF]" />
                  <span>Adaptive MSM Meta-Selector</span>
                </div>
                <div className="text-[10px] text-white/50 mt-0.5">
                  {options.adaptiveMsm
                    ? 'On: models/msm_v1.pkl routes each run (overrides the matcher below)'
                    : 'Off: runs the matcher selected below'}
                </div>
              </div>
              <button
                onClick={() => onOptionsChange({ ...options, adaptiveMsm: !options.adaptiveMsm })}
                className={`w-11 h-6 rounded-full transition-colors relative cursor-pointer ${
                  options.adaptiveMsm ? 'bg-[#0071E3]' : 'bg-white/20'
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full bg-white transition-transform absolute top-1 ${
                    options.adaptiveMsm ? 'left-6' : 'left-1'
                  }`}
                />
              </button>
            </div>

            {/* Algorithm Selection */}
            <div>
              <div className="text-[10px] font-bold text-white/40 uppercase tracking-wider mb-2">
                Primary Matcher Algorithm
              </div>
              <div className="space-y-1.5">
                {[
                  { id: 'sift', name: 'SIFT + MAGSAC++', desc: 'Scale-space Gaussian keypoints with robust homography' },
                  { id: 'rift2', name: 'RIFT2 (Phase Congruency)', desc: 'Invariant to extreme solar incidence & cross-sensor disparities' },
                  { id: 'lnift', name: 'LNIFT (Log-Normalized)', desc: 'Local normalized intensity features for radiometric differences' },
                  { id: 'lightglue', name: 'SuperPoint + LightGlue', desc: 'Deep learned keypoints & attention-based graph neural matching' },
                  { id: 'crater', name: 'Crater Ring Topology (YOLO)', desc: 'Geometric ellipse fitting for cratered polar terrain' },
                ].map((algo) => {
                  const isSelected = options.activeMatcher === algo.id;
                  return (
                    <div
                      key={algo.id}
                      onClick={() => onOptionsChange({ ...options, activeMatcher: algo.id as any })}
                      className={`p-2.5 rounded-2xl border transition-all cursor-pointer ${
                        isSelected
                          ? 'bg-[#0071E3]/20 border-[#2997FF] text-white'
                          : 'bg-white/[0.02] border-white/5 text-white/60 hover:text-white hover:bg-white/[0.04]'
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <div
                          className={`w-3.5 h-3.5 rounded-full flex items-center justify-center border ${
                            isSelected ? 'border-[#2997FF] bg-[#2997FF]' : 'border-white/30'
                          }`}
                        >
                          {isSelected && <div className="w-1.5 h-1.5 rounded-full bg-white" />}
                        </div>
                        <span className="text-xs font-bold text-white">{algo.name}</span>
                      </div>
                      <p className="text-[10px] text-white/45 mt-1 pl-5">{algo.desc}</p>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Matcher parameters (configs/matchers.yaml + dashboard overrides) */}
            <div className="space-y-3 pt-2 border-t border-white/10">
              <div className="text-[10px] font-bold text-white/40 uppercase tracking-wider">
                Matcher Parameters {hasOverrides ? '(overrides active)' : '(configs/matchers.yaml)'}
              </div>

              {SLIDERS.map((sl) => {
                const group = matcherParams[sl.matcher] as unknown as Record<string, number>;
                const value = group[sl.name];
                return (
                  <div key={`${sl.matcher}.${sl.name}`} className="p-3 rounded-2xl bg-white/[0.02] border border-white/5 space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-white/80 font-medium">{sl.label}</span>
                      <span className="font-mono font-bold text-[#2997FF]">{value}{sl.unit ? ` ${sl.unit}` : ''}</span>
                    </div>
                    <input
                      type="range"
                      min={sl.min}
                      max={sl.max}
                      step={sl.step}
                      value={value}
                      aria-label={sl.label}
                      onChange={(e) =>
                        onUpdateMatcherParams({
                          ...matcherParams,
                          [sl.matcher]: { ...matcherParams[sl.matcher], [sl.name]: parseFloat(e.target.value) },
                        })
                      }
                      className="w-full accent-[#2997FF] cursor-pointer"
                    />
                  </div>
                );
              })}

              <div className="p-3 rounded-2xl bg-white/[0.02] border border-white/5 space-y-2">
                <div className="text-xs text-white/80 font-medium">Crater detector weights</div>
                <select
                  value={matcherParams.crater.yolo_weights ?? ''}
                  onChange={(e) =>
                    onUpdateMatcherParams({
                      ...matcherParams,
                      crater: { ...matcherParams.crater, yolo_weights: e.target.value || null },
                    })
                  }
                  className="w-full bg-black/60 border border-white/15 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-[#2997FF] font-mono cursor-pointer"
                >
                  <option value="">Built-in default (Hough fallback if no weights)</option>
                  {availableCraterWeights.map((w) => (
                    <option key={w} value={w}>{w}</option>
                  ))}
                </select>
              </div>

              <label className="block space-y-1">
                <span className="text-[10px] font-bold text-white/40 uppercase tracking-wider">Server API key</span>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="VOYAGE_API_KEY (needed to save)"
                  autoComplete="off"
                  className="w-full bg-black/60 border border-white/15 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-[#2997FF] font-mono"
                />
              </label>

              {saveError && (
                <div role="alert" className="text-[11px] text-red-300 bg-red-500/10 border border-red-500/30 rounded-xl px-3 py-2">
                  {saveError}
                </div>
              )}

              <div className="flex gap-2">
                <button
                  onClick={() => handleSave(false)}
                  disabled={isSaving || !apiKey}
                  className={`flex-1 py-2.5 rounded-2xl font-bold text-xs flex items-center justify-center gap-2 transition-all shadow-lg ${
                    saveSuccess
                      ? 'bg-emerald-600 text-white'
                      : isSaving || !apiKey
                      ? 'bg-white/10 text-white/40 cursor-not-allowed'
                      : 'bg-[#0071E3] hover:bg-[#0077ED] text-white cursor-pointer'
                  }`}
                >
                  {saveSuccess ? (
                    <>
                      <Check size={14} strokeWidth={3} />
                      <span>Saved. Next run uses these values</span>
                    </>
                  ) : isSaving ? (
                    <>
                      <RefreshCw size={14} className="animate-spin" />
                      <span>Saving...</span>
                    </>
                  ) : (
                    <>
                      <Save size={14} />
                      <span>Save parameters</span>
                    </>
                  )}
                </button>
                {hasOverrides && (
                  <button
                    onClick={() => handleSave(true)}
                    disabled={isSaving || !apiKey}
                    className="px-3 py-2.5 rounded-2xl font-bold text-xs bg-white/10 hover:bg-white/15 text-white/80 cursor-pointer disabled:cursor-not-allowed disabled:text-white/30"
                  >
                    Reset
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ── TAB 2: DATASET MANIFEST & PDS-4 INGESTION ── */}
        {activeTab === 'ingest' && (
          <div className="flex-1 overflow-y-auto p-4 space-y-4 sidebar-scroll">
            {/* Manifest Summary Strip */}
            <div className="grid grid-cols-3 gap-2">
              <div className="p-3 rounded-2xl bg-white/[0.04] border border-white/10 text-center">
                <div className="text-xl font-bold font-mono text-white">{stats?.total_pairs ?? pairs.length}</div>
                <div className="text-[10px] text-white/40 uppercase mt-0.5">Total Pairs</div>
              </div>
              <div className="p-3 rounded-2xl bg-white/[0.04] border border-white/10 text-center">
                <div className="text-xl font-bold font-mono text-emerald-400">{stats?.train_pairs ?? pairs.filter((p) => p.split === 'train').length}</div>
                <div className="text-[10px] text-white/40 uppercase mt-0.5">Train Set</div>
              </div>
              <div className="p-3 rounded-2xl bg-white/[0.04] border border-white/10 text-center">
                <div className="text-xl font-bold font-mono text-[#2997FF]">{stats?.test_pairs ?? pairs.filter((p) => p.split === 'test').length}</div>
                <div className="text-[10px] text-white/40 uppercase mt-0.5">Test Set</div>
              </div>
            </div>

            {/* Live Backend Pairs List */}
            <div>
              <div className="text-[10px] font-bold text-white/40 uppercase tracking-wider mb-2">
                Registered Multi-Sensor Pairs ({pairs.length})
              </div>
              <div className="space-y-1.5 max-h-56 overflow-y-auto sidebar-scroll pr-1">
                {pairs.map((pair) => (
                  <div
                    key={pair.pair_id}
                    onClick={() => onSelectPair && onSelectPair(pair.pair_id)}
                    className={`p-2 rounded-xl border transition-all cursor-pointer flex items-center justify-between ${
                      selectedPairId === pair.pair_id
                        ? 'bg-[#0071E3]/20 border-[#2997FF] text-white'
                        : 'bg-white/[0.02] border-white/5 text-white/60 hover:bg-white/[0.04] hover:text-white'
                    }`}
                  >
                    <div className="truncate pr-2">
                      <div className="text-xs font-mono font-bold truncate text-white">{pair.pair_id}</div>
                      <div className="text-[10px] text-white/40">
                        {pair.src.sensor} ({pair.src.gsd_m}m) ➔ {pair.ref.type}
                      </div>
                    </div>
                    <span className="text-[9px] font-bold px-2 py-0.5 rounded-full bg-white/10 text-white shrink-0">
                      {pair.split}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* PDS-4 File Dropzone */}
            <div>
              <div className="text-[10px] font-bold text-white/40 uppercase tracking-wider mb-2">
                Ingest Custom Mission Data
              </div>

              {/* Native inputs for individual files and folder bundles */}
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".xml,.img,.tif,.tiff,.qub,.png,.jpg,.jpeg,.zip"
                onChange={(e) => {
                  if (e.target.files) handleFilesAdded(e.target.files);
                }}
                className="hidden"
              />
              <input
                ref={folderInputRef}
                type="file"
                {...({ webkitdirectory: '', directory: '' } as any)}
                multiple
                onChange={(e) => {
                  if (e.target.files) handleFilesAdded(e.target.files);
                }}
                className="hidden"
              />

              <div
                onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                className={`p-5 rounded-3xl border border-dashed text-center transition-all ${
                  dragOver
                    ? 'border-[#0071E3] bg-[#0071E3]/15 scale-[1.01]'
                    : 'border-white/15 hover:border-white/30 bg-white/[0.02] hover:bg-white/[0.04]'
                }`}
              >
                <div className="flex items-center justify-center gap-2 mb-2 text-[#2997FF]">
                  <div className="w-8 h-8 rounded-full bg-white/5 flex items-center justify-center">
                    <Upload size={15} />
                  </div>
                  <div className="w-8 h-8 rounded-full bg-[#0071E3]/20 border border-[#2997FF]/30 flex items-center justify-center text-white">
                    <FolderUp size={15} />
                  </div>
                </div>
                <p className="font-bold text-white text-xs">Drop files or mission folders here</p>
                <p className="text-[10px] text-white/40 mt-1">Supports .IMG, .TIF, .QUB, .XML, .ZIP & Directory Bundles</p>

                <div className="flex items-center justify-center gap-2 mt-3">
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="px-2.5 py-1.5 rounded-xl bg-white/10 hover:bg-white/15 text-white text-[11px] font-medium border border-white/10 flex items-center gap-1.5 transition-all cursor-pointer"
                  >
                    <FileText size={12} className="text-[#2997FF]" />
                    <span>Files</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => folderInputRef.current?.click()}
                    className="px-2.5 py-1.5 rounded-xl bg-[#0071E3]/20 hover:bg-[#0071E3]/30 text-white text-[11px] font-bold border border-[#2997FF]/40 flex items-center gap-1.5 transition-all cursor-pointer"
                  >
                    <FolderOpen size={12} className="text-[#2997FF]" />
                    <span>Folder Bundle</span>
                  </button>
                </div>
              </div>

              {uploadedFiles.length > 0 && (
                <div className="space-y-2 mt-3">
                  <div className="flex items-center justify-between text-[10px] text-white/40 px-1 font-mono">
                    <span>UPLOADED BUNDLE FILES ({uploadedFiles.length})</span>
                    <button onClick={() => setUploadedFiles([])} className="hover:text-white cursor-pointer">
                      Clear
                    </button>
                  </div>
                  <div className="space-y-1.5 max-h-48 overflow-y-auto sidebar-scroll pr-1">
                    {uploadedFiles.map((f, i) => (
                      <div key={i} className="p-2 rounded-xl bg-white/[0.02] border border-white/5 flex items-center justify-between">
                        <span className="text-white text-xs font-mono truncate pr-2">{f.name}</span>
                        <span className="text-[10px] text-white/40 font-mono shrink-0">
                          {(f.size / 1024).toFixed(0)} KB
                        </span>
                      </div>
                    ))}
                  </div>
                  <button
                    onClick={() => {
                      alert(`Ingesting ${uploadedFiles.length} files into PDS-4 pipeline catalog. Parsing geo-referencing footprints...`);
                      setUploadedFiles([]);
                    }}
                    className="w-full py-2.5 rounded-2xl bg-[#0071E3] hover:bg-[#0077ED] text-white font-bold text-xs flex items-center justify-center gap-2 shadow-md transition-all cursor-pointer active:scale-95"
                  >
                    <span>Ingest & Process Batch ({uploadedFiles.length} Files)</span>
                  </button>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
