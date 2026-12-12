exec(open('vstats.py').read().split("n=0; bad=0")[0])
def s(x): return f"{x['mean']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] {x['neg']}/8 neg"
lv=lambda t,m='ausuc',sub=None: np.mean([np.nanmean(r) for r in A(t,m,sub)])
for t in ('ref_F','ref_F_sw','ref_binproto','ref_ncm','ref_ridge','F_sw_sep','binproto_Wsep','F_sw_wn','ridge_ext_ha','fecam_ext_ha','slda_ext_ha','fecam_cont_ext_ha'): print('level',t,round(lv(t),2))
print('chipF-binproto',s(nb(A('ref_F','ausuc'),A('ref_binproto','ausuc'))))
print('chipF-ncm',s(nb(A('ref_F','ausuc'),A('ref_ncm','ausuc'))))
print('chipF-ridge',s(nb(A('ref_F','ausuc'),A('ref_ridge','ausuc'))))
print('binproto-ncm',s(nb(A('ref_binproto','ausuc'),A('ref_ncm','ausuc'))))
print('F_sw-binproto (reg gap)',s(nb(A('ref_F_sw','ausuc'),A('ref_binproto','ausuc'))))
print('D1',s(nb(A('F_sw_sep','ausuc'),A('binproto_Wsep','ausuc'))))
print('G',s(nb(A('F_sw_sep','ausuc'),A('ref_F_sw','ausuc'))))
print('sep-binproto Wv',s(nb(A('F_sw_sep','ausuc'),A('ref_binproto','ausuc'))))
for m in ('new_common','wn'):
  print('sep-bpWsep',m,s(nb(A('F_sw_sep',m),A('binproto_Wsep',m)))); print('sep-F_sw',m,s(nb(A('F_sw_sep',m),A('ref_F_sw',m)))); print('sep-ncm',m,s(nb(A('F_sw_sep',m),A('ref_ncm',m))))
print('sep-ncm ausuc',s(nb(A('F_sw_sep','ausuc'),A('ref_ncm','ausuc'))))
for m in ('new0','base0','ha0'): print('sep-ncm default',m,s(nb(A('F_sw_sep',m),A('ref_ncm',m))))
print('wn arm: D1',s(nb(A('F_sw_wn','ausuc'),A('binproto_Wwn','ausuc'))),' G',s(nb(A('F_sw_wn','ausuc'),A('ref_F_sw','ausuc'))))
print('binproto_Wsep - binproto_Wv',s(nb(A('binproto_Wsep','ausuc'),A('ref_binproto','ausuc'))))
print('per-fold D1',np.round(nb(A('F_sw_sep','ausuc'),A('binproto_Wsep','ausuc'))['fv'],3))
print('per-fold G',np.round(nb(A('F_sw_sep','ausuc'),A('ref_F_sw','ausuc'))['fv'],3))
print('per-fold binproto_Wsep - Wv',np.round(nb(A('binproto_Wsep','ausuc'),A('ref_binproto','ausuc'))['fv'],3))
for h in ['teen','slda','fecam','ridge','logreg','fecam_cont']:
    sym=f'{h}_ext_au' if h!='teen' else 'teen_sep'
    print('host',h,'re-sel - v7',s(nb(A(f'{h}_sep','ausuc'),A(f'ref_{h}','ausuc'))),'| sep - head(crit-sym)',s(nb(A('F_sw_sep','ausuc'),A(f'{h}_sep','ausuc'))),'| sep - ',sym,s(nb(A('F_sw_sep','ausuc'),A(sym,'ausuc'))), 'new_common', s(nb(A('F_sw_sep','new_common'),A(sym,'new_common'))))
for t in ('F_sw_ep2','F_sw_ep3','F_sw_ep5','F_sw_ep10','F_sw_npc5','F_sw_npc25'):
    print(t,'-F_sw',s(nb(A(t,'ausuc'),A('ref_F_sw','ausuc'))),'| -binproto',s(nb(A(t,'ausuc'),A('ref_binproto','ausuc'))), '| new_common -F_sw', s(nb(A(t,'new_common'),A('ref_F_sw','new_common'))))
for r in ('lo','c','hi','chip'):
    t='ap_'+r; print(t,'bin',s(nb(A(t,'ausuc','ncm'),A(t,'ausuc','ncm_cont'))),'| Fsw-bp',s(nb(A(t,'ausuc','F_sw'),A(t,'ausuc','binproto'))),'| bp-ncm',s(nb(A(t,'ausuc','binproto'),A(t,'ausuc','ncm'))),'| Fsw-ncm',s(nb(A(t,'ausuc','F_sw'),A(t,'ausuc','ncm'))))
    print('   new_common bin',s(nb(A(t,'new_common','ncm'),A(t,'new_common','ncm_cont'))),'Fsw-bp',s(nb(A(t,'new_common','F_sw'),A(t,'new_common','binproto'))))
for h in ['fecam','fecam_cont','slda','ridge','logreg']:
    print('ext',h,'ha - v7',s(nb(A(f'{h}_ext_ha','ausuc'),A(f'ref_{h}','ausuc'))),'| au - v7',s(nb(A(f'{h}_ext_au','ausuc'),A(f'ref_{h}','ausuc'))),'| chipF - ext_ha',s(nb(A('ref_F','ausuc'),A(f'{h}_ext_ha','ausuc'))))
