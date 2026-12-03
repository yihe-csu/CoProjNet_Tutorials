def axis_mm(fig,r):
 W,H=fig.get_size_inches()*25.4;x,y,w,h=r
 return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])

def text_mm(fig,x,y,text,**kw):
 W,H=fig.get_size_inches()*25.4
 return fig.text(x/W,1-y/H,text,va=kw.pop('va','top'),fontsize=kw.pop('fontsize',6),color=kw.pop('color','black'),**kw)

def heading(fig,y,letter,title):
 text_mm(fig,2,y,letter,fontsize=8,weight='bold');text_mm(fig,7,y+.15,title,fontsize=7)

def spatial_base(fig,rect,case=bcase):
 a=axis_mm(fig,rect);a.set(xlim=(LIMITS[0,0],LIMITS[1,0]),ylim=(LIMITS[0,1],LIMITS[1,1]))
 a.set_aspect('equal');a.set_axis_off();return a

def draw_b_spatial(fig,y=0):
 heading(fig,y+2,'b','Reference-derived candidates recover spatially detected neurons')
 text_mm(fig,7,y+9,'Reference-derived BLA-I candidates')
 text_mm(fig,64,y+9,'Revealed spatial BLA-I detections')
 text_mm(fig,7,y+13,'Reference-only logistic · '+CASE)
 text_mm(fig,64,y+13,f'{int(bcase.detected.sum()):,} / {len(bcase):,} spatial detections')
 left=dark_b_axis(fig,[7,y+17,46,36.5]);right=dark_b_axis(fig,[64,y+17,46,36.5])
 # Prediction display uses a deliberately truth-free table and no label-dependent styling.
 d=b_prediction_view
 im=left.scatter(d.ML_new,d.DV_new,c=d.score,s=.72,cmap=B_SCORE_CMAP,norm=Normalize(0,SCORE_MAX),lw=0,rasterized=True,zorder=1)
 selected=d.loc[d.candidate_selected]
 candidates=left.scatter(selected.ML_new,selected.DV_new,s=3.2,c=B_GOLD,edgecolors=B_GOLD_EDGE,linewidths=.15,rasterized=True,zorder=4)
 assert len(im.get_offsets())==5659 and len(candidates.get_offsets())==100
 # Disjoint evaluation categories: every right-map cell is drawn exactly once.
 masks=[~bcase.candidate_selected & ~bcase.detected,~bcase.candidate_selected & bcase.detected,bcase.candidate_selected & bcase.detected,bcase.candidate_selected & ~bcase.detected]
 expected=[4787,772,37,63]
 assert np.stack(masks).sum(axis=0).tolist()==[1]*len(bcase)
 style=[dict(s=.72,c=B_BG,lw=0),dict(s=1.15,c=B_TEAL,lw=0),dict(s=3.2,c=B_GOLD,edgecolors=B_GOLD_EDGE,linewidths=.15),dict(s=5.2,facecolors='none',edgecolors=B_GOLD,linewidths=.50)]
 for z,(mask,n,kw) in enumerate(zip(masks,expected,style),1):
  sub=bcase.loc[mask];assert len(sub)==n
  artist=right.scatter(sub.ML_new,sub.DV_new,rasterized=True,zorder=z,**kw)
  assert len(artist.get_offsets())==n
 assert left.get_xlim()==right.get_xlim() and left.get_ylim()==right.get_ylim()
 cb=fig.colorbar(im,cax=axis_mm(fig,[7,y+55.6,18,1.3]),orientation='horizontal',ticks=[0,.1,.2])
 cb.outline.set_linewidth(.35);cb.ax.tick_params(length=1.3,pad=1,width=.35,labelsize=6)
 text_mm(fig,27,y+55.2,'Score')
 W,H=fig.get_size_inches()*25.4
 fig.add_artist(Line2D([41/W],[1-(y+56.3)/H],transform=fig.transFigure,marker='o',markersize=2.8,markerfacecolor=B_GOLD,markeredgecolor=B_GOLD_EDGE,markeredgewidth=.15,linestyle='none'))
 text_mm(fig,43,y+55.2,'Top 100')
 text_mm(fig,64,y+55.2,f'{int((bcase.candidate_selected & bcase.detected).sum())} / {int(bcase.candidate_selected.sum())} detected')
 b_legend(fig,y)
 return [left,right]

def deterministic_offsets(values):
 # Display-only lanes; the horizontal data values are untouched.
 vals=np.asarray(values);offset=np.zeros(len(vals));placed=[]
 for i in np.argsort(vals,kind='stable'):
  for lane in [0,1,-1,2,-2,3,-3]:
   z=lane*.075
   if all(abs(vals[i]-vals[j])>14 or abs(z-offset[j])>.070 for j in placed):break
  offset[i]=z;placed.append(i)
 return offset

def draw_b_statistics(fig,y=0):
 text_mm(fig,126,y+9,'Across-section permutation check')
 text_mm(fig,126,y+13,f'100 candidates × {int(observed.n_sections)} sections')
 text_mm(fig,127,y+18,f'{len(perm)} within-mouse label shuffles')
 ax=axis_mm(fig,[127,y+22,30,23])
 ax.set_facecolor('none')
 values=perm.total_hits_at_K.to_numpy();offset=deterministic_offsets(values)
 grey=ax.scatter(values,.90+offset,s=12,c='#AAB4BB',lw=0,zorder=3)
 assert len(grey.get_offsets())==20 and np.array_equal(grey.get_offsets()[:,0],values)
 mean=float(values.mean());real=float(observed.total_hits_at_K)
 ax.plot([mean,mean],[.63,1.17],color='#56636D',lw=.7,zorder=4)
 ax.scatter([real],[.05],s=21,c=B_OBS,marker='D',lw=0,zorder=4)
 ax.text(mean,1.32,f'Mean {mean:.1f}',ha='center',va='bottom',fontsize=6)
 ax.text(real,.40,'Observed labels',ha='center',va='bottom',fontsize=6)
 ax.text(real+40,.05,f'{real:.0f}',ha='left',va='center',fontsize=6)
 ax.set(xlim=(380,965),ylim=(-.20,1.65),yticks=[],xticks=[400,600,800])
 ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='x',length=2,pad=1.5,width=.4)
 text_mm(fig,127,y+50,'Detected BLA-I cells in shortlist')
 text_mm(fig,127,y+54,f'Observed − shuffle mean: +{real-mean:.1f}')
 text_mm(fig,127,y+58,'Mean section AP')
 text_mm(fig,127,y+62,f'Observed {observed.mean_within_section_AP:.4f} · shuffle {perm.mean_within_section_AP.mean():.4f}')
 return ax

def draw_panel_b(fig,y=0):
 pair=draw_b_spatial(fig,y);stats=draw_b_statistics(fig,y);return pair,stats

def dark_b_axis(fig,rect):
 ax=spatial_base(fig,rect)
 ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,facecolor=B_BLACK,edgecolor='none',zorder=0))
 return ax

def b_legend(fig,y):
 # Explicit marker identity is preserved in both the map and the legend.
 W,H=fig.get_size_inches()*25.4
 keys=[Line2D([],[],marker='o',linestyle='none',markerfacecolor=B_BG,markeredgecolor='none',markersize=2.5,label='Not detected'),
       Line2D([],[],marker='o',linestyle='none',markerfacecolor=B_TEAL,markeredgecolor='none',markersize=2.5,label='Detected'),
       Line2D([],[],marker='o',linestyle='none',markerfacecolor=B_GOLD,markeredgecolor=B_GOLD_EDGE,markeredgewidth=.25,markersize=3,label='Selected · detected'),
       Line2D([],[],marker='o',linestyle='none',markerfacecolor='none',markeredgecolor=B_GOLD,markeredgewidth=.55,markersize=3,label='Selected · not detected')]
 text_mm(fig,7,y+61.5,'Revealed map:')
 fig.legend(handles=keys,loc='upper left',bbox_to_anchor=(26/W,1-(y+61.5)/H),bbox_transform=fig.transFigure,ncol=4,frameon=False,handlelength=.8,handletextpad=.35,columnspacing=.9,borderaxespad=0)
