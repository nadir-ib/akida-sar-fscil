"""Deney kayit altyapisi — sonuc bolumunde gerekecek her sey burada toplanir.

Kullanim:
    tk = Tracker('deney_adi', cfg_dict)
    tk.log_data(...); tk.log_history(...); tk.log_chip(model, device)
    tk.log_closed(y_true, y_pred, class_names)
    tk.log_open(known_scores, unknown_scores, y_true, y_pred)
    tk.save()
"""
import os, sys, json, time, socket, platform, hashlib, subprocess, datetime
import numpy as np

ROOT = '/home/umut/DEV/Radar-Classification'
RUNS = f'{ROOT}/runs'


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return None


def capture_env():
    """Tekrarlanabilirlik icin ortamin tam kaydi."""
    import importlib.metadata as md
    pkgs = {}
    for p in ('tensorflow','keras','tf_keras','akida','cnn2snn','akida-models',
              'quantizeml','numpy','scikit-learn','scipy','Pillow'):
        try: pkgs[p] = md.version(p)
        except Exception: pkgs[p] = None
    env = {
        'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'hostname': socket.gethostname(),
        'platform': platform.platform(),
        'python': sys.version.split()[0],
        'packages': pkgs,
        'env_vars': {k: os.environ.get(k) for k in
                     ('TF_USE_LEGACY_KERAS','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS',
                      'TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS')},
        'cpu': _sh("lscpu | grep 'Model name' | head -1 | cut -d: -f2 | xargs"),
        'cpu_cores': os.cpu_count(),
        'ram_gb': round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1),
        'kernel': platform.release(),
        'gpu': _sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
        'akida_driver': _sh("lsmod | grep -c akida_pcie"),
    }
    try:
        # TRACKER_SKIP_DEVICE=1: paralel CPU islerinde cip kilidine dokunma (29 Eylul, analist A5)
        if os.environ.get('TRACKER_SKIP_DEVICE') == '1':
            raise RuntimeError('TRACKER_SKIP_DEVICE=1 — cihaz sorgulanmadi')
        import akida
        d = akida.devices()[0]
        env['akida_device'] = {
            'desc': str(d.desc), 'version': str(d.version),
            'ip_version': str(d.ip_version), 'n_nps': len(d.mesh.nps),
            'memory': list(d.memory) if hasattr(d, 'memory') else None,
            'soc': str(d.soc),
            'power_measurement_available': d.soc is not None,
        }
    except Exception as e:
        env['akida_device'] = {'error': str(e)}
    return env


def sha_of_paths(paths):
    """Dosya listesinin AD + BOYUT ozeti — veri surumu takibi.

    DIKKAT: icerik hash'i DEGILDIR. Dosya icerigi hic okunmaz; yalniz basename ve
    getsize karistirilir. Ayni ad ve boyutta farkli icerik ayni ozeti verir.
    (Tur-10 denetimi: eski docstring "icerik ozeti" diyordu, yanlisti.)
    """
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(os.path.basename(p).encode())
        h.update(str(os.path.getsize(p)).encode())
    return h.hexdigest()[:16]


def _pget(params, key, default=None, as_str=False):
    """Akida parametre nesnesi eksik anahtarda AttributeError degil ValueError atar."""
    try:
        v = getattr(params, key)
    except (AttributeError, ValueError, KeyError):
        return default
    return str(v).split('.')[-1] if as_str else v


def analytic_macs(layers_info):
    """MAC sayimi — Akida v1 `macs` alanini doldurmuyor.

    B2 (denetim): Akida havuzlamayi katmana FUZYONLAR. `output_dims` havuzlama SONRASI
    boyuttur, ama konvolusyon havuzlama ONCESI cozunurlukte kosar. Havuzlama oncesi
    uzamsal boyut = output_dims x pooling_stride. Kernel boyutu da sabit 9 degil,
    katmanin gercek kernel_height*kernel_width degeri.
    """
    tot, per, breakdown = 0, {}, {}
    for li in layers_info:
        ind, outd, t = li['input_dims'], li['output_dims'], li['type']
        # Akida pool_type TAMSAYI enum dondurur: 0=NoPooling, 1=MaxPooling, 2=GlobalAvgPooling.
        # Havuzlama yokken stride -1 gelir; -1 ile carpmak iki negatifin birbirini goturdugu
        # sessiz bir hataya yol acar (conv2d'de tam olarak bu oluyordu), bu yuzden 1'e sabitlenir.
        pt = str(li.get('pool_type', '0'))
        psx = li.get('pooling_stride_x') or 1
        psy = li.get('pooling_stride_y') or 1
        psx = psx if isinstance(psx, int) and psx > 0 else 1
        psy = psy if isinstance(psy, int) and psy > 0 else 1
        if pt in ('2', 'GlobalAvgPooling', 'Global'):
            ho, wo = ind[0], ind[1]
        else:
            ho, wo = outd[0] * psy, outd[1] * psx
        kh = li.get('kernel_height') or 3
        kw = li.get('kernel_width') or 3
        if 'Separable' in t:
            dw = ho * wo * ind[2] * kh * kw          # depthwise
            pw = ho * wo * ind[2] * outd[2]          # pointwise 1x1
            n = dw + pw
            # Y-3: ayrinti AYRI sozlukte; per{} toplanabilir kalmali
            breakdown[li['name']] = {'depthwise': int(dw), 'pointwise': int(pw)}
        elif 'InputConv' in t or 'Convolutional' in t:
            n = ho * wo * ind[2] * outd[2] * kh * kw
        elif 'FullyConnected' in t:
            n = ind[0] * ind[1] * ind[2] * outd[2]
        else:
            n = 0
        per[li['name']] = int(n)
        tot += n
    assert sum(per.values()) == tot, "macs_per_layer toplami total ile uyusmuyor"
    return int(tot), per, breakdown


class Tracker:
    def __init__(self, name, config):
        self.name = name
        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.dir = f'{RUNS}/{ts}_{name}'
        os.makedirs(self.dir, exist_ok=True)
        self.t0 = time.time()
        self.m = {
            'run_name': name, 'run_dir': self.dir,
            'config': config, 'environment': capture_env(),
            'data': {}, 'training': {}, 'model': {}, 'hardware': {},
            'closed_set': {}, 'open_set': {}, 'notes': [], 'warnings': [],
        }
        print(f"[tracker] kayit dizini: {self.dir}", flush=True)

    def note(self, s):
        self.m['notes'].append(s); print(f"[not] {s}", flush=True)

    def warn(self, s):
        self.m['warnings'].append(s); print(f"[UYARI] {s}", flush=True)

    # ---------- veri ----------
    def log_data(self, *, known, unknown, split_rule, train_files, test_files,
                 unknown_files, class_counts, leak_check):
        self.m['data'] = {
            'known_classes': known, 'unknown_classes': unknown,
            'split_rule': split_rule,
            'n_train': len(train_files), 'n_test': len(test_files),
            'n_unknown': len(unknown_files),
            'class_counts': class_counts,
            'train_sha': sha_of_paths(train_files),
            'test_sha': sha_of_paths(test_files),
            'unknown_sha': sha_of_paths(unknown_files),
            'leak_check': leak_check,
        }
        if leak_check.get('n_leaked', 0) > 0:
            self.warn(f"VERI SIZINTISI: {leak_check['n_leaked']} test ornegi egitimde")

    # ---------- egitim ----------
    def log_history(self, tag, hist):
        h = {k: [float(x) for x in v] for k, v in hist.history.items()}
        self.m['training'][tag] = {
            'epochs_run': len(next(iter(h.values()))),
            'final': {k: v[-1] for k, v in h.items()},
            'best_val_acc': max(h.get('val_accuracy', [0])),
            'best_epoch': int(np.argmax(h.get('val_accuracy', [0]))) + 1,
        }
        import csv
        with open(f'{self.dir}/history_{tag}.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['epoch'] + list(h.keys()))
            for i in range(len(next(iter(h.values())))):
                w.writerow([i+1] + [h[k][i] for k in h])

    # ---------- model / cip ----------
    def log_chip(self, ak_model, device, n_timing_repeats=5, timing_batch=None):
        layers = []
        for l in ak_model.layers:
            p = l.parameters
            names = list(l.get_variable_names())
            # B3: SeparableConvolutional'in agirliklari IKI degiskende: weights + weights_pw
            wvars = {n: l.get_variable(n) for n in names if 'weight' in n.lower()}
            n_w = int(sum(v.size for v in wvars.values())) if wvars else None
            n_nz = int(sum((v != 0).sum() for v in wvars.values())) if wvars else None
            entry = {
                'name': l.name, 'type': str(p.layer_type).split('.')[-1],
                'input_dims': list(l.input_dims), 'output_dims': list(l.output_dims),
                'input_bits': l.input_bits,
                'act_bits': getattr(p, 'act_bits', None),
                'weights_bits': getattr(p, 'weights_bits', None),
                'n_weights': n_w, 'n_nonzero': n_nz,
                'weight_vars': {n: int(v.size) for n, v in wvars.items()},
                'nonzero_per_var': {n: int((v != 0).sum()) for n, v in wvars.items()},
                'variables': names,
                'pool_type': _pget(p, 'pool_type', 'NoPooling', as_str=True),
                'pooling_stride_x': _pget(p, 'pooling_stride_x'),
                'pooling_stride_y': _pget(p, 'pooling_stride_y'),
                'stride_x': _pget(p, 'stride_x'),
                'stride_y': _pget(p, 'stride_y'),
                'kernel_height': _pget(p, 'kernel_height'),
                'kernel_width': _pget(p, 'kernel_width'),
                'n_nps': len(l.mapping.nps) if getattr(l.mapping, 'nps', None) is not None else None,
            }
            if entry['n_weights']:
                entry['connection_sparsity'] = 1 - entry['n_nonzero'] / entry['n_weights']
                entry['weight_bytes'] = entry['n_weights'] * (entry['weights_bits'] or 8) / 8
            layers.append(entry)
        macs_tot, macs_per, macs_bd = analytic_macs(layers)
        fp = sum(l.get('weight_bytes', 0) or 0 for l in layers)
        seq = ak_model.sequences[0]
        self.m['model'] = {
            'layers': layers,
            'n_layers': ak_model.layer_count,
            'footprint_weight_bytes': fp,
            'program_bytes': len(seq.program) if seq.program else None,
            'total_macs_analytic': macs_tot, 'macs_per_layer': macs_per,
            'macs_breakdown_separable': macs_bd,
            'overall_connection_sparsity':
                1 - sum(l['n_nonzero'] for l in layers if l['n_nonzero'] is not None)
                  / sum(l['n_weights'] for l in layers if l['n_weights'] is not None),
        }
        cc = {str(k).split('.')[-1]: v for k, v in ak_model.component_count.items()}
        self.m['hardware'] = {
            'backend': str(seq.backend), 'n_passes': len(seq.passes),
            'component_count': cc, 'total_components': sum(cc.values()),
            'device_total_nps': len(device.mesh.nps),
            'np_utilization': sum(cc.values()) / len(device.mesh.nps),
        }
        if timing_batch is not None:
            self._timing(ak_model, timing_batch, n_timing_repeats)

    def _timing(self, ak, X, reps):
        ak.forward(X[:min(20, len(X))])          # isinma
        tp = []
        for _ in range(reps):
            t = time.perf_counter(); ak.forward(X); tp.append(len(X) / (time.perf_counter() - t))
        lat = []
        for i in range(min(100, len(X))):
            t = time.perf_counter(); ak.forward(X[i:i+1]); lat.append((time.perf_counter() - t) * 1000)
        lat = np.array(lat)
        st = ak.statistics
        self.m['hardware']['timing'] = {
            'throughput_img_s_mean': float(np.mean(tp)), 'throughput_img_s_std': float(np.std(tp)),
            'throughput_repeats': [float(x) for x in tp], 'throughput_batch_size': int(len(X)),
            'single_stream_ms_mean': float(lat.mean()), 'single_stream_ms_median': float(np.median(lat)),
            'single_stream_ms_p95': float(np.percentile(lat, 95)),
            'single_stream_ms_p99': float(np.percentile(lat, 99)),
            'single_stream_ms_max': float(lat.max()),
            'wcet_over_mean': float(lat.max() / lat.mean()),
            'akida_fps_field': float(st.fps) if st.fps else None,
            'inference_clk': int(st.inference_clk) if st.inference_clk else None,
            'program_clk': int(st.program_clk) if st.program_clk else None,
            'energy_field': st.energy, 'powers_field': dict(st.powers) if st.powers else {},
        }
        if not st.powers:
            self.note("Guc olcumu yok: bu kartta SoC ve guc sayaci bulunmuyor "
                      "(device.soc is None). NeuroBench sistem izi enerji metrikleri raporlanamaz.")

    # ---------- sonuclar ----------
    def log_closed(self, y_true, y_pred, class_names, tag='chip'):
        from sklearn.metrics import (accuracy_score, confusion_matrix,
                                     precision_recall_fscore_support, balanced_accuracy_score)
        cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
        pr, rc, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=range(len(class_names)), zero_division=0)
        self.m['closed_set'][tag] = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
            'per_class': {class_names[i]: {'precision': float(pr[i]), 'recall': float(rc[i]),
                                           'f1': float(f1[i]), 'support': int(sup[i])}
                          for i in range(len(class_names))},
            'confusion_matrix': cm.tolist(), 'class_names': class_names,
        }
        np.savetxt(f'{self.dir}/confusion_{tag}.csv', cm, fmt='%d', delimiter=',',
                   header=','.join(class_names), comments='')

    def log_open(self, known_scores, unknown_scores, y_true=None, y_pred=None, tag='chip',
                 score_from_same_model=True):
        from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
        k, u = np.asarray(known_scores, float), np.asarray(unknown_scores, float)
        lab = np.r_[np.ones(len(k)), np.zeros(len(u))]; sc = np.r_[k, u]
        auroc = float(roc_auc_score(lab, sc))
        aupr_in = float(average_precision_score(lab, sc))
        aupr_out = float(average_precision_score(1 - lab, -sc))
        roc_fpr, roc_tpr, roc_thr = roc_curve(lab, sc)
        i95 = int(np.argmax(roc_tpr >= 0.95))
        res = {
            'auroc': auroc, 'aupr_known': aupr_in, 'aupr_unknown': aupr_out,
            'fpr_at_95tpr': float(roc_fpr[i95]), 'threshold_at_95tpr': float(roc_thr[i95]),
            'n_known': int(len(k)), 'n_unknown': int(len(u)),
            'imbalance_unknown_over_known': float(len(u) / len(k)),
            'known_mean': float(k.mean()), 'known_std': float(k.std()),
            'unknown_mean': float(u.mean()), 'unknown_std': float(u.std()),
            'n_unique_scores': int(len(np.unique(sc))),
            'tie_fraction': float(1 - len(np.unique(sc)) / len(sc)),
        }
        # OSCR — ARPL referans uygulamasiyla BIREBIR (iCGY96/ARPL, sgvaze/osr_closed_set_all_you_need).
        # Skaler OSCR-AUC'un de-facto referansi bu kod; Vaze ve ark. ICLR 2022 ile yayildi.
        # Dhamija, Gunther & Boult (NeurIPS 2018) skaler AUC degil CCR@FPR raporlar.
        #
        # DIKKAT — referans kod INDEKS dilimlemesi yapar, ESIK semantigi DEGIL.
        # s_k[i+1:] / s_u[i:] bir bag blogunun ORTASINDAN keser ve hicbir esigin
        # uretemeyecegi calisma noktalari dogurur. Bag orani yuksek yontem bundan kazanir:
        # bu projede olculdu, cip potansiyeli +0.0169 (bag 0.90), MLS +0.0017 (bag 0.48).
        # Bu yuzden ASAGIDA iki deger birden hesaplanir:
        #   oscr_auc            — ARPL uyumlu, yayinlanmis sayilarla KARSILASTIRILABILIR
        #   oscr_auc_achievable — yalnizca gercek esiklerle ulasilabilen noktalar, BAG-GUVENLI
        # Makalede ikisi de raporlanir.
        #
        # NOT: sonlu orneklemde mukemmel bir siniflandirici bile tam 1.0 vermez; hata O(1/N).
        if y_true is not None and y_pred is not None:
            correct = (np.asarray(y_pred) == np.asarray(y_true)).astype(float)
            kt = np.r_[correct, np.zeros(len(u))]        # bilinen VE dogru siniflandirilmis
            ut = np.r_[np.zeros(len(k)), np.ones(len(u))]
            idx = sc.argsort()
            skt, sut = kt[idx], ut[idx]
            n = len(sc)
            ccr = np.zeros(n + 2); fpr = np.zeros(n + 2)
            for i in range(n - 1):
                ccr[i] = skt[i + 1:].sum() / len(k)      # KATI: i'inci degerin USTUNDE
                fpr[i] = sut[i:].sum() / len(u)          # DAHIL: i'inci degerden itibaren
            ccr[n], fpr[n] = 0.0, 0.0
            ccr[n + 1], fpr[n + 1] = 1.0, 1.0
            pts = sorted(zip(fpr.tolist(), ccr.tolist()), reverse=True)
            fx = np.array([p[0] for p in pts][::-1]); cx = np.array([p[1] for p in pts][::-1])
            res['oscr_auc'] = float(np.trapezoid(cx, fx))
            res['oscr_curve'] = {'ccr': cx.tolist(), 'fpr': fx.tolist()}
            # BAG-GUVENLI varyant: yalnizca gercek esiklerle ulasilabilen calisma noktalari
            best = {}
            for t in np.unique(sc):
                f = float((u >= t).sum() / len(u))
                c = float((correct.astype(bool) & (k > t)).sum() / len(k))
                best[f] = max(best.get(f, 0.0), c)
            best.setdefault(0.0, 0.0); best.setdefault(1.0, max(best.values()))
            af = np.array(sorted(best)); ac = np.array([best[f] for f in af])
            res['oscr_auc_achievable'] = float(np.trapezoid(ac, af))
            res['oscr_inflation'] = res['oscr_auc'] - res['oscr_auc_achievable']
            # GHOST (Gunther grubu, arXiv 2502.03359) skaler AUC'u elestirip sabit calisma
            # noktalarini tercih eder — cip uygulamasinda daha savunulabilir.
            # Y-2: np.interp hicbir esikle elde edilemeyen degerler uretiyordu. Adim
            # fonksiyonu kullanilir: FPR<=q olan en buyuk CCR. 1e-3 RAPORLANMAZ —
            # n_unknown ~270 icin en kucuk olculebilir sifir-olmayan FPR ~0.0037.
            res['ccr_at_fpr'] = {}
            for q in (1e-2, 1e-1):
                m_ = af <= q + 1e-12
                res['ccr_at_fpr'][f'{q:g}'] = float(ac[m_].max()) if m_.any() else 0.0
            res['ccr_at_fpr_note'] = ('adim fonksiyonu (FPR<=q icindeki en buyuk CCR); '
                                      f'en kucuk olculebilir FPR = {1/len(u):.4f}')
            closed_acc = float(correct.mean())
            res['closed_acc_on_known'] = closed_acc
            res['oscr_chance_level'] = closed_acc / 2    # sans seviyesi 0.5 DEGIL
            res['oscr_ceiling'] = closed_acc
            res['score_matches_decision'] = bool(score_from_same_model)   # W7
        self.m['open_set'][tag] = res
        np.savez(f'{self.dir}/scores_{tag}.npz', known=k, unknown=u,
                 y_true=np.asarray(y_true) if y_true is not None else np.array([]),
                 y_pred=np.asarray(y_pred) if y_pred is not None else np.array([]))
        if res['n_unique_scores'] < 10:
            self.warn(f"[{tag}] yalnizca {res['n_unique_scores']} benzersiz skor — "
                      "esiklemeye dayali metrikler kaba kuantize, OSCR guvenilmez.")
        if res['tie_fraction'] > 0.5:
            self.warn(f"Skorlarin %{res['tie_fraction']*100:.0f}'i esit degerli "
                      "(tam sayi popcount). Siralamaya dayali metrikler etkilenebilir.")
        return res

    @classmethod
    def resume(cls, run_dir):
        """Onceki asamanin manifestini yukleyip ustune yazmaya devam et."""
        import json as _j
        o = cls.__new__(cls)
        o.dir = run_dir; o.t0 = time.time()
        o.m = _j.load(open(f'{run_dir}/manifest.json'))
        o.name = o.m['run_name']
        o.m.setdefault('stages', []).append({'resumed_at': datetime.datetime.now().isoformat()})
        o._prev_duration = o.m.get('duration_sec', 0.0)
        print(f"[tracker] devam ediliyor: {run_dir}", flush=True)
        return o

    def save(self, stage=None):
        d = round(time.time() - self.t0, 1)
        self.m.setdefault('stage_durations', {})
        if stage:
            self.m['stage_durations'][stage] = d
            self.m[f'{stage}_complete'] = True
        # W4: duration_sec artik EZILMIYOR, birikiyor
        self.m['duration_sec'] = round(getattr(self, '_prev_duration', 0.0) + d, 1)
        with open(f'{self.dir}/manifest.json', 'w') as f:
            json.dump(self.m, f, indent=1, ensure_ascii=False)
        print(f"[tracker] kaydedildi: {self.dir}/manifest.json "
              f"({self.m['duration_sec']}s, {len(self.m['warnings'])} uyari)", flush=True)
        return self.dir
