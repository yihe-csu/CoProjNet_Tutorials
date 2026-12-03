def draw_consensus_bars(ax,stats,COLORS,INK):
    x=np.array([.5,1.5])
    lower=ax.bar(x,stats.strict,width=.66,color=COLORS['Strict consensus'],lw=0)
    upper=ax.bar(x,stats.other_pooled,bottom=stats.strict,width=.66,
                 color=COLORS['Other pooled candidates'],lw=0)
    for i,row in enumerate(stats.itertuples()):
        ax.annotate(f'{row.strict:,}',(x[i],row.strict/2),xytext=(0,3.7),textcoords='offset points',
                    ha='center',va='center',fontsize=7.1,weight='bold',color=INK)
        ax.annotate(row.display_percent,(x[i],row.strict/2),xytext=(0,-4.5),textcoords='offset points',
                    ha='center',va='center',fontsize=6.25,color=INK)
    ax.set(xlim=(-.04,2.04),ylim=(0,3600),xticks=x,xticklabels=stats.display_name,
           yticks=[0,1800,3600],yticklabels=['0','1,800','3,600'])
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='x',length=0,pad=2,labelsize=6.3,colors=INK)
    ax.tick_params(axis='y',length=1.35,pad=1.6,labelsize=6,colors=INK)
    assert all(a.get_y()==0 for a in lower)
    assert [int(a.get_height()+a.get_y()) for a in upper]==[3600,3600]
    return ax
