import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':9,'figure.figsize':(4.2,2.7),'axes.spines.top':False,'axes.spines.right':False})
def save(name):
    plt.tight_layout();plt.savefig(name+'.pdf');plt.close()
u=np.arange(20,44,2); a=np.array([24.2,24.7,24.5,23.6,24.9,24.2,25.3,32.2,31.6,33.1,28.3,28.6]);b=np.array([23.9,24.7,24.4,23.9,25.3,24.5,27.1,35.1,34.1,34.1,31.6,30.1]);print('mean delta',np.mean(b-a))
plt.plot(u,a,'o-',label='Previous');plt.plot(u,b,'s--',label='Retrofit');plt.xlabel('Rack position (U)');plt.ylabel('Exhaust temperature (°C)');plt.legend();save('rack')
P=np.linspace(20,200,181)
for name,alpha,rho,cp,dp,ls in [('DTC',.8,997,4180,100000,'-'),('Immersion',.98,800,2000,30000,'--')]:
    V=alpha*P*1000/(rho*cp*10);pump=dp*(P/100)**2*V/.65/1000;aux=pump+alpha*P/15+(1-alpha)*P/4;plt.plot(P,aux,ls,label=name);print(name,V[80]*1000,pump[80],1+aux[80]/100)
plt.xlabel('IT load (kW)');plt.ylabel('Auxiliary power (kW)');plt.legend();save('power')
A,D=np.meshgrid(np.linspace(.7,1,100),np.linspace(10,200,100));Z=1+(D*1000*A*100000/(800*2000*10)/.65/1000+A*100/15+(1-A)*100/4)/100
plt.contourf(A,D,Z,levels=16,cmap='viridis');plt.colorbar(label='Partial PUE');plt.xlabel('Liquid capture fraction');plt.ylabel('Pressure drop (kPa)');save('sensitivity')
t=np.arange(601)
for R in [.045,.055]:plt.plot(t,35+700*R*(1-np.exp(-t/(1200*R))),label=f'R = {R} K/W')
plt.xlabel('Time (s)');plt.ylabel('Junction temperature (°C)');plt.legend();save('transient')
fig,ax=plt.subplots(figsize=(4.2,2.4));ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis('off')
for x,y,s in [(2,5,'Chip / cold plate'),(7.5,5,'Manifold / CDU'),(2,3,'Server / bath'),(7.5,3,'Pump / exchanger'),(7.5,1,'Facility rejection')]:ax.text(x,y,s,ha='center',va='center',bbox=dict(boxstyle='round,pad=.4',fc='white',ec='black'),fontsize=8)
for x,y,X,Y in [(3.8,5,5.7,5),(3.8,3,5.7,3),(7.5,2.6,7.5,1.4),(9.3,5,9.6,5),(9.6,5,9.6,1),(9.6,1,9.1,1)]:ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='->',lw=.8))
save('architecture')
