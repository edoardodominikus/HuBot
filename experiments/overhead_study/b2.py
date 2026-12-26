from common import *
for k,z,pin in (("W04",28,(958,297)),("W02",14,(971,356)),("W06",28,(939,259)),("W05",28,0),("W40",28,(374,337)),("W38",28,(387,292))): print(k,z,"centre px saved pose",c.s.project([[*WALL[k][0],z]])[0].round(1),"pin",pin)
