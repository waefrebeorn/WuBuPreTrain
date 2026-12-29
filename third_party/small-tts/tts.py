# small-tts, adapted from Vox Lilt. One character per phone, space for silence.
P = ' iIeaAOoUuV@REywrlmnNszSZfvTDhpbtdkgYWQBC'
V = 'iIeaAOoUuV@REYWQ'

def table(s):
  return dict(pair.split(':') for pair in s.split())

words = table("""
a:@ about:@bWt above:@bVv across:@krOs again:@gen ago:@go ai:EY allows:@lWz
almost:Olmost also:Olso always:OlwEz amazing:@mEzIN america:@merIk@ another:@nVDR
answer:ansR any:eni anyone:eniwVn anything:eniTIN april:Epr@l are:Ar around:@rWnd
artificial:Art@fIS@l as:az away:@wE banana:b@nan@ be:bi beautiful:byut@f@l because:bIkOz
been:bIn before:bIfOr begin:bIgIn behind:bIhYnd believe:bIliv beyond:biAnd bite:bYt
both:boT bread:bred break:brEk breath:breT brother:brVDR build:bIld built:bIlt bus:bVs
busy:bIzi button:bVt@n buy:bY by:bY byte:bYt california:kal@fOrny@ car:kAr care:ker
carry:keri center:sentR challenge:Bal@nC cheese:Biz children:BIldr@n china:BYn@
chinese:BYniz chocolate:BOkl@t city:sIti climb:klYm close:kloz coffee:kOfi come:kVm
common:kAm@n computer:k@mpyutR connection:k@nekS@n cook:kUk cough:kOf couple:kVp@l
course:kOrs dependencies:dIpend@nsiz didnt:dId@nt difference:dIfr@ns different:dIfr@nt
digital:dICIt@l do:du does:dVz dog:dOg doing:duIN dollar:dAlR done:dVn dont:dont
door:dOr e:i early:Rli easy:izi eleven:Ilev@n engineer:enC@nir english:INglIS
enough:InVf even:iv@n evening:ivnIN every:evri everyday:evridE everyone:evriwVn
everything:evriTIN exactly:Igzaktli example:Igzamp@l excited:IksYtId eye:Y family:fam@li
father:fADR favorite:fEvr@t feather:feDR finally:fYn@li floor:flOr fly:flY foot:fUt
for:fOr forgot:fRgAt four:fOr fourteen:fOrtin friday:frYdE friend:frend from:frVm
front:frVnt full:fUl future:fyuBR garden:gArd@n get:get girl:gRl give:gIv goes:goz
going:goIN gone:gOn great:grEt guide:gYd has:haz have:hav he:hi head:hed heart:hArt
hello:h@lo here:hir hey:hE hour:Wr how:hW human:hyum@n hundred:hVndr@d i:Y im:Ym
important:ImpOrt@nt intelligence:Intel@C@ns interesting:Intr@stIN into:Intu is:Iz
isnt:Iz@nt ive:Yv january:CanyuEri judge:CVC juice:Cus july:CulY june:Cun key:ki
kind:kYnd kitchen:kIB@n know:no language:laNgwIC later:lEtR laugh:laf learn:lRn
leave:liv light:lYt listen:lIs@n live:lIv lived:lIvd local:lok@l london:lVnd@n long:lON
loose:lus love:lVv lovely:lVvli machine:m@Sin many:meni matrix:mEtrIks me:mi
measure:meZR merry:meri million:mIly@n minute:mIn@t model:mAd@l moment:mom@nt
monday:mVndE monkey:mVNki month:mVnT most:most mother:mVDR move:muv movie:muvi
music:myuzIk my:mY natural:naBr@l neural:nUr@l new:nu nineteen:nYntin ninety:nYnti
noise:nQz noisy:nQzi nothing:nVTIN november:novembR now:nW ocean:oS@n october:AktobR
of:@v often:Of@n once:wVns one:wVn only:onli open:op@n openai:op@nEY orange:Or@nC
other:VDR our:Wr over:ovR own:on paper:pEpR paris:perIs people:pip@l person:pRs@n
piano:piano please:pliz pretty:prIti previous:privi@s program:program
pronunciation:pr@nVnsiES@n pure:pyUr put:pUt python:pYTAn quality:kwAl@ti
question:kwesB@n quiet:kwY@t rained:rEnd read:rid ready:redi real:ri@l really:ri@li
remember:rImembR repeat:rIpit robot:robAt rule:rul said:sed save:sEv say:sE says:sez
science:sY@ns second:sek@nd sentence:sent@ns seven:sev@n she:Si shoe:Su sign:sYn
singing:sININ single:sINg@l slowly:sloli sofa:sof@ soft:sOft some:sVm someone:sVmwVn
something:sVmTIN sometimes:sVmtYmz song:sON source:sOrs sugar:SUgR sure:SUr
synthesis:sInT@sIs synthesizer:sInT@sYzR system:sIst@m table:tEb@l talk:tOk
technology:teknAl@Ci than:Dan that:Dat the:D@ their:Der them:Dem then:Den there:Der
these:Diz they:DE thing:TIN this:DIs those:Doz though:Do thought:TOt through:Tru
thumb:TVm to:tu today:t@dE together:t@geDR tomorrow:t@mAro tonight:t@nYt too:tu
touch:tVB tts:tities tuesday:tuzdE two:tu united:yunYtId upon:@pAn us:Vs use:yuz
uses:yuzIz using:yuzIN usual:yuZu@l usually:yuZu@li very:veri view:vyu village:vIl@C
vine:vYn visitor:vIzItR walk:wOk want:wAnt war:wOr warm:wOrm was:wVz watch:wAB
water:wOtR we:wi weather:weDR wednesday:wenzdE welcome:welk@m were:wR what:wVt where:wer
who:hu whole:hol why:wY win:wIn wind:wInd window:wIndo without:wIDWt woman:wUm@n
women:wImIn wonderful:wVndRf@l wont:wont writing:rYtIN written:rIt@n wrong:rON yes:yes
you:yu young:yVN your:yOr youre:yOr yourself:yRself youve:yuv zero:ziro
""")
rules = table("""
ai:E air:er alk:Ok all:Ol ar:Ar au:O augh:O aw:O ay:E c:k ch:B cial:S@l ck:k dge:C e_:
ea:i ear:ir ee:i ei:E eigh:E er:R ew:yu ful:f@l i:I ie:i ie_:Y igh:Y ild:Yld ind:Ynd
ing:IN ir:R ize:Yz j:C kn:n ment:m@nt ness:n@s ng:N nge:nC nk:Nk o:A o_:o oa:o oi:Q
old:old oo:u ood:Ud ook:Uk or:Or ou:W ough:Vf ould:Ud ous:@s ousa:Wz@ ouse:Ws ow:W ow_:o
oy:Q ph:f q:k qu:kw sch:sk sh:S sion:Z@n syll:sIl tch:B th:T tial:S@l tion:S@n ture:BR
u:V ue:u ur:R wh:w wor:wR wr:r x:ks ye_:Y ype:Yp
""")

def read(w):
  if w in words: return words[w]
  if w.endswith('s') and (w[:-1] in words or len(w)>4 and w.endswith(('es','ings'))
      and not w.endswith(('ches','shes','xes','sses','zes'))):
    p = read(w[:-1])
    return p + ('s' if p[-1] in 'ptkfT' else 'Iz' if p[-1] in 'szSZBC' else 'z')
  if len(w)>4 and w.endswith('ing'):
    r = w[:-3]
    if r in words or r.endswith('y'): return read(r)+'IN'
    if r+'e' in words or r[-1] in 'vnz' and r[-2] in 'io': return read(r+'e')+'IN'
  if len(w)>4 and w.endswith('ed') and w[-3] not in 'aeiouy':
    r = w[:-2]
    p = read(r+'e' if r+'e' in words else r)
    return p + ('Id' if p[-1] in 'td' else 't' if p[-1] in 'pkfsSTB' else 'd')

  # Longest match first. The underscore marks a word ending.
  out = ''
  w += '_'
  while len(w)>1:
    a,b,c,d = (w+'   ')[:4]
    n = next((k for k in (4,3,2) if w[:k] in rules),1)
    prev = out[-1:]
    seen = any(v in V for v in out)
    if n>1: p = rules[w[:n]]
    elif a in 'aeiou' and b not in 'aeiouywx' and (
        c=='e' and d in '_ds' or c=='y' and d=='_' or w[1:5]=='tion'):
      p = ('E','i','Y','o','yu')['aeiou'.index(a)]
    elif a in 'cg' and b in 'eiy': p = 's' if a=='c' else 'C'
    elif a=='e' and b in 'sd' and c=='_' and seen:
      p = 'I' if prev in ('szSBCZ' if b=='s' else 'td') else ''
    elif w=='s_' and prev in V+'ndgbvylmrN': p = 'z'
    elif a=='y' and b not in 'aeiou_': p = 'I'
    elif w=='y_': p = 'i' if seen else 'Y'
    elif w=='le_' and prev not in V+'y': p = '@l'
    else:
      p = rules.get(a,a)
      n += a==b
    out += p
    w = w[n:]
  return out

def phones(ws):
  result = []
  for j,w in enumerate(ws):
    p = read(w)
    vs = [i for i,c in enumerate(p) if c in V]
    k = next((i for i in vs if p[i]!='@'),vs[0] if vs else 0)
    if len(vs)>1 and w in 'computer about before hello believe remember behind connection without today together tomorrow tonight example around because begin repeat above'.split():
      k = vs[1]
    weak = w in 'a an the of and or to as is it on at in with for by are has that can will was from be do could would should were'.split()
    for i,c in enumerate(p):
      def dist(x): return abs(x-i)+.3*(x<i)
      stress = abs(k-i)<=2 and p[k]!='@' and all(dist(x)>=dist(k) for x in vs[:4])
      result.append((P.index(c),(i==0)-.5,(i+1==len(p))-.5,stress-.5,j==len(ws)-1,weak,i==k,j))
  return result

def phrases(text):
  ws = []
  w = ''
  for c in text.lower().strip()+'.':
    if 'a'<=c<='z':
      w += c
    elif c not in "'’":
      ws.extend(w[i:i+80] for i in range(0,len(w),80))
      w = ''
      if c in '0123456789':
        ws.append('zero one two three four five six seven eight nine'.split()[int(c)])
      if ws and (c in '.,!?;:\n' or len(ws)>28):
        yield ws,c
        ws = []

# Weights adapted from HTS Working Group CMU ARCTIC SLT 1.05
# https://hts-engine.sourceforge.net/ CC BY 3.0 https://creativecommons.org/licenses/by/3.0/
def unpack(data,freq):
  lut = []
  for i,n in enumerate(freq):
    lut.extend([(i-31,n,len(lut))]*n)
  state = 0
  stream = iter(data)
  def row(size):
    nonlocal state
    out = []
    for _ in range(size):
      while state < 1<<24:
        c = next(stream)
        state = state*92 + c-33-(c>34)-(c>92)
      block,offset = divmod(state,4096)
      value,n,start = lut[offset]
      state = block*n+offset-start
      out.append(value)
    return out
  return [[row(n) for _ in range(m)] for m,n in ((210,44),(40,44),(41,40),(141,18))]

A,U,O,H = unpack(
 b"'XeG|wHTXVq<h?sdD:Zeap,8eTtSZnoa#8b[r,Sr.GE4+Uf;ZUyD&#FSW9IA}Hw8fv6Aq8%7A.'>g&R<V,ZXEf$C.RxbU*a2=wNh=(Qn]O_!`SW&n_tvUs}."
 b"/Hc=jE;h}gaGHf`XTQo6A'XRum/6ZP,O9x?*ssl/B5W-ktZ.h|`6vtKf)rhK8aqd[.v4kH&R='*C.|BDTn[khQeD|F-O!Aeb:JOE^XHZlsi-eGp]a7HJ?+w$"
 b"/U'XG{*EhHiylM!mN/}~N.U-0EIeL_rDD#AJl!mv+x_]wsCc$|l^W)};+L`Q!KdE)@DiDeT'bkCtzn6-03%y<`+ov$R9jdoEJ<qgze9L-xnPM5a&J(`]x:+K"
 b"+_yqd1TV#B@j_oK+XDN.snwog?b1'l~f=6gL4l~h4Ujh$({Vuu;5{1$Ib</|65WVQ!?Cj0OpY,x]j#(H.g}1$dQBF<M&]l>0=Mu;{=R2ES]=fwOlR*|Yf'Ct"
 b"vU3S|JS$bydeKstPm#^HRS5f_,H*[<I?{h&c7Y`[KIdXI(-Noy%O)0HXq(7;q-:Ka5V`b%'4<Jjd8bEBP@Dwq~H:g8B0~ypo,(Cop3f;.6}s#Kfs-BaG#cRn"
 b">GIlBy%>kNj_;zKZ4COhbXV#7znS`5)X9f<df8&LQoT_Iwiy|r!KbS]Yp2!hzKodf<B~%njTRf3/tbGb(*AYE{t~+?>jPKX+6<}aw9h`wN6'$f0y3*6$4p:Y"
 b"N-)2psoM@_1vwn^K[>Vj5H!/3(QKiEaawUmT-e19[VUDxYwhzfQib0(N4i)}EvqC*m|7WAP`|YwR}bj^vPqE7![>AhFV>3jju$@Fu_/vT@QZNE>[~1M#9&T3"
 b"qlYnbOP+JqXNJrg_G2%Nq{C4:_m51>:/-TsEv(j#k8c/l(F*x$qlLfO5{Ksfrk/=PQ>6)O4`2HqS}R[QM!grj+/pgu=^pm@d&&K%XE~l0q)G:q,tiJqa9m(}"
 b"KP_8/E]CH1l*s'qH)`d*aeIFgOaDA6~JZCJXLdvU`3}X0l4VT6'OITe!Ft_,Q'f|b&%Xb.&?bRy$)%RLuG??vL+KMHqINBUM=^n_Rk&#uE_VbWws,qRQaDF]"
 b".RC!3)[r:GYgiAgP3|Fc:eUjX%tLV[6Q{kx;^JzR'K{('3Lm(_{Hg.b5xmjnH:6C/nNcPEfV'p;nPcBzGJ>!fF!D|4l'O){|vRMs?I{YCljc7d8H|bCc;s'5"
 b"EsE*F%N=.k*!6`QhVh0.Cn?Q<.ws8d4F;dhT;uF4_gH$*^|iZ~d'^GR-CEB{KouUHazf0pK%{wqt1}fTJNw,~zVy7p[rQ:lR(D-TwRLt_p{:KWBT-2PXU7:{"
 b"^B$7=NZr]4_O#@ebsz;^b8^&76Bd*J}^p=q:J_;:QhB[,X6cXt%+I7K'PZD-^}VdC&azK='|rpk2K/P(lnAgV,T/6wEk?HjrL/WoX]:,o([oqbdOsEzA4DeT"
 b"}Jz<gr0*+:,uHVYkOG;!gqae9ghD&$Q?k=nPlH$pV@C1tUpPb.]H'FPv4yn1`'{`?[H>jZe=i_vI&wh/>*=`[:*_jLNt|lJ|a/2;$}#m_j<{(T|9cMlSOUCZ"
 b"FKqE~x+_Za$_<:CGP<.ssUyt-djlsZ^'?iEB'?lm`?d4;Smj^2]g0(y?U(MxOzxTEnnb42^jK~%0Y=lbm.cAUe]k$Uf/>M$qJC?0hO>g!ds.f4Do?H6:HkGW"
 b"$3x78pQ/Q*{@<E88jinV.GjSy&m>V`WQfmfvNy$E~l.`M4{lj%r2+d29DOZ0/Bz8sBj,~>52KFH|=NrzRa%MN0p8q#VtH?UxUzMgi.rxr!o(A&g3J/'AE/yM"
 b"7NX[Q9#DC)2rC~sQuVj}|Fca=4T@FVw/z-J?n1~):CZI+_pE5mgb9nb:6Gk(t[|jTj3o-|Ib|$Xv&5v6_!%?{IKjXA;17nVSO3j^Jp},Cj$qw,YBc5@KrKy="
 b"gyN5g{3z@i+=*L;S2X?vcvm3|>!1*c}ye*uW-Ewmt3,_Thh[Psf*j|8%G:PH??-I[X[9/J:&3ta#Nk^aZm_<K=~epo<];{AaVwhp`A<[yL>ot_~e#95jq>/k"
 b"{Plu:Tx0rd_2;u`v^{q(_DQ4.<<Ocx:)y<0!I>9|kj`w3&7srHG+kZ#wf,%'JaBu,h~U.:lJtz)V<i<R=A{z]sVFY-CqC(JO|}W7*5rn.jSdTFJOsSd.j(h}"
 b"LOB`Vk;g}?_no;dR=|$ew2oCX1aBPS:(QG-W{+ueve]9yeN/=v=,J3yq{(6aZ}Tz<.r6z7$*'8k/ZJ'YW[4;%5V%zKD!yo4j4?+&Y_ST/$m:UNx2%z+o*c!L"
 b".Frq^O?dWw@_m%5zRGAFxDP+S%>hbE<Np'(9+tUxRR@`JC&OIru^Zd;H?ha8q:s{b@(.Z30QNa[a7[Hlc(W@j*mF0p1oH[6ZS*uM+/8R/b,Ibc$6`vr*!XY'"
 b"ZOR}3H=p=iiw8*m2{5Sra~rKQ%Da@{0SO[W_+&&zh`Uf#)]p2-Q#BtAfM$ywmV1759VP!,8z!'3KDaTOTp1(_'>_V~]dSH[^uB~o}E%!vSMFm(=i*zQGJ>>-"
 b";}Sg)si*Bq,fw49>j|19nUg8iP-BhZJ!^=8[lzn3&eEtQtm-[)j#r$.q5s*B:6SvDz/!oV%Wi-?d7ZdP`kj#Ok{|Dog2iN33OC9'Z1@b5#h'*fBm~bvynB<5"
 b"wX3g2u-n`}Il6T.s[]B.a^|C(T5K#NfQ%?6j]sGS$y*sC(mL0_s2cQG!&*cU1iRw~{vSvIRfe0UujJsFM1HunM0m2;SwksR,li+}S-x4%O+jsp)3Sead<5~}"
 b"+wd:50(W_p8g'm?e&I4UVpE:f$=]^FrF}%k=TQ5j:}K%vi2u@?<P_K`[rn2e&w4fak`uI?$?7V5gXk:hHH[+3[]&$2^aG|Iz=qVvb3AFF@qEl*:{QBfjVFjH"
 b"rNfZybJX>6$'?k7z|L<}6A5li1`1C+Vs[IfY&@.)&@e`*8^2oj)}lfqoXA*!c5Uxup,R9S_fXuH<3ecVf[t@e9*ugv6j9eI0n(qgA|@0GYM{=Y)d6$b5C%q@"
 b"&~=mFk3a}6q)P)[ok{8eeoe&y#m&MfVU?oi&cKa.![-Mv_3SVR~!|V@`'_D$&]s3>t=R:<}+wq>3x:qjZtff'lv1nSFsbX@WeQ/gVjK}A@nR<Vo_':{/uaeI"
 b"!5mS~wH|OS%?njPVcqc._LWV$k1xVloNPfqs*[e})C?qnrT#9'8V/-k0cofpFf]1Tu3#qG41x]n3yYmF%i<*Ayv188P|E[xONw6n[hVn@v~bZ@:KO5`}D[8|"
 b"'iR;mi`,6~UyKzIhq}bTUl{|C_FsV;YO<x2Vu~JyALfjZC25MNzg<NdPl*U+(gGg/4,8Kd<!oZy[i4COe<6l};cpmkQ!HvtIB/#oqUF1(,?[sap3eFtS3SdL"
 b"===:ZaoB40(J&`2QdW7*mf356$`w6&jYiO'tX52yQXg~=&x&BeOg@eR9rB1#rarun;^*?EOp.20)w5G=2)n1h'KJHR)gj/|XVF?vvPM>|5;,lIcV-LEVJn-P"
 b"wyk|64UR^W7G:.TXkV{1z!=b__;j]RB4C9=kZ42't;h.,ENq;/V*?y|A/sPZ>$xqQ-dtl(MEs1yCA?.y)~,LTI:mAsF!/{:W+VUv6GWb915eh;L=fN^+&==="
 b"*T&c8ahlTx^8H6=TC_]cg?]>RhJKdkt>+WXW'ylu!t7iwoKj(B`|,MoE_Wqixrm5V96LWRw1pj`ifv3UI,7,]O3u6<d]{dN{R]e30YA~O#5RahC!qE*vLv^S"
 b"i6$?NE9;+[GE,+_W${=qNul8[+6:hm6&E&(pj9^_*c_Q]M''&oAk(`pO<-|K_1pHh>-}J(Glth_?[/&HA0|*yo_YAX;a1([jsF3x=%6!4VuN)PujOHP`3L^K"
 b"g#})wZ3LyzFTSmGT}F6wcLJt?nDG;ws@U6x<yv!At2'K_X3TZihQ%lv8</M#~jrm(}dAJQ2,dkzG^ezOZg8DbFmPcHm30#x(^Y}R=.mp-H)(iYe#-,+Ujsr|"
 b"1IF<j6@<'}^q%3p=(CpHd3,L:ZLf?mT;2yW]`UQ4]BzJ<`t!B/U4F.X^YIacl17'D2bgX(B%WTBLN&`9Q,-U~e*n&5&}%sGL[{Fs?PoM4>}NLN=W8>C``}V8"
 b"vZifUek;EGBp+#+>9X]9J=>M%~%c*0L_ix*@}cLS[7jx!y`5$2;t(Vceq&Bi8',<x4I`-5rH%bTKG6zXmOLqNKj4,&6@QL@[[qpVDmV[J)0p&?lIuVVzK[On"
 b"|8+H1[-V.RB~don,DKw2s-u}as#h4dSJT~D1pN%f@Y1Er88UW$aIZJX*j2[Jc(&Ihb&-6w(bp&G<V)-+?iwtCcpv#B}yNgI3OMIo_RN:+:pfV!`Jo?[0uYxK"
 b"~yiCG6|,LeW[LZFdl:]+HblLg@,mK^>8q@[+c^ou+R8(#}A|*vxi;pXQ*Hu@Zl^UY{~/ZMY*Q~^*dqqXSzquuvQ5,|AG+~uH:+sgAU{RkC{Keb8u@N9=^pkz"
 b"xI-L|@~b]xav[s?yO'mR#[jLyfCK[ytd^U;BE&f'-+(Eq-XKqV~i_#^HHy}V&%o/;]'L;b2:xdT-;<!B8321fYP4e^klb%'Jh/]/Dw]$p5LXtj^9DYZ%<V:1"
 b"hsL~<1)`mJ))FkD2Ukuv8{E^nA,NCin{tT<K7VSHPGdWEOtjOu='Iwn3J[7w4.[5o%2:*Ne<`RBcl+Pnp)^=`TIdhWn(ChS.li`.d@ov:CcUIIqSFyPI?NMD"
 b";/H$D_|FA^}$oCBQTwsqj;8B76Inc5]gnRcUc:X./vHU$sygk8}=:kp_eTxj&7-#D3<=G?uZqP10-CNl[<]zr&#Qll(J:m(QP7]n;A`[9l2VekGwKi`YMgd*"
 b"4aQ/9Gcf6[]t%qG[)>ZB3S9dB'b9v0JxXAJ}kbz|E~*/(h'%Ov[8@{.&Qu@xkFlMQ>P8w5PFUYo4TY'~@TiO$a!wBmUuHek|/pGui8+J6BaCraP21>WQSZPS"
 b":VZs_eNF-bC_iCzn_D:k2cB,PHG*f89w!X-HNK%m(Q5Yj.ik24LP$rw@usP,LBG8sUlNSmQiwca>F{x+zS`;I{m'C+7j^.s)Nud`F{wWp0$k@(Us9W&$:j3?"
 b"IIbQ%+Sb10xDIlN_*gWQ*1)p[3MP-2<<{*|$O<(Iu!um;3ZYCr)hJ_2BuR$}2j;l-[HA>*x1+vn7Q)*4?L{*Vc$8r5;jf/rv'lNGHm9z*c63~z,1:fc=KB45"
 b"ev?gKinrc&Z;z2jlL;Mo,qO@ixLIbl8z{-Q~hA`Wl|@42>@(GBLC(%T3J[7Mfqys-ydLw'tUXG,at~!FnkurhzLL[qF#`(i&;(9t:KFo:7hh*/!iOW3!O1gE"
 b"3C)Z}&Gj:cn6Vb]nPIdKX@P/yPcd?n6'0sl+%e;8,^U-2axOBZ1@9JsOgj'xf(b5-!qfg(,wPoGhU;Jqgz/aLF;!K[)Z*wn1uie#X9fED/#Zd%&m~3t<G&Vs"
 b"&5&mo2T6B&arSc_GU]nz5%+.ZU]h(D=UR~M|-EolTtoB9fLg3ZjyZ|p,d^*:>j%vGxE%!u)D5j8gl]%Q&a}^Y-Y3A8Vx-+4}]$edq+X7v*qe;D>CpoEk7Juo"
 b"N@D!R{KE?+&+>M[6=A.Injj]P.i9>_&CP$!U9;Mk,OQeyYV(yf>qZfF6zJp2XTwt1*1bI4L1QTZ0H6|9[^PaeHnVSJ<!WvdQ9jYB0$BSt3Z%-h?!DvGi>j]i"
 b"<e>R6*P[nF<!{efcKP9vQE_>)QuubJ!3uwJ8,!^dPBAb6X6Q~[.55d:,hZMO-u3!|*A[BE3NHT%!u/'=o_BiCN^yokM^^|2hq'r=OBqsEmtr'I(gW]8{7hk1"
 b".%kA[xz}<jWMO&4:&KjK??mibUB.!S|}OwnSpQ[aj(|EQ~>k[t?*c/k{}@'vSg:DcttG#b?N(7X8`Om,=G:@+p~DB^ZCX%36nzzw<R1=DiJkMkX[^AIO':{5"
 b"ty+{cY/4_uN(D?t}Qkqo>j:Dbk_c4cVQTzkcJnf-WZY2a)ORWZ5h@Rh%dQ2^_8WIBHad_!7Z2qy`Ca09U6yDV+LYE2mamW>%N8#u]>2AtzRn0zD'>bgX~F;0"
 b"G}#Ymem<NGv{Ndds{`B{d*ogNZBR5I)Tyi3Yd+El@GRDbwru#O,^xL]v7+7n0M%1&?k!6T_|RqmhagKPxaS7D5,N_f>.p+F]lOqQ['f+|?+/TXu^K?<;SM^."
 b"oK5mtE#Wbx}XkTA`g`O:/J24gw:Z|eV)yW%[L0%YFu&z'o]S2eda;<ez-m4D%G@v[4P}0d^ETen[U=;Ik2UWW=W%;iSXT+Vh;^CRpG/WR-<9qyH*K?K(Y0G@"
 b"UCmBXD`8H/xHPX:B%2qA^-`sq^1d=8,=*+{u6V&cIOG:oM^3S,!;(xdJ{pJ7Nit2Dkm&d<w>8co)lY`6K-|k9M>H#Z)KiZhCom=n%YseF%,LJ33}sYanTANS"
 b"JFm06L=3:yTC4B[xU>^hI;=6TA]MTGESGEuO!RLNE-<AW7(Ks))qJT)yNuXF%6sO8uek(&:a+EKO^&qA0raG,t2Rr>Dd(1C_PTnAXFzP-+(PjPHzIt]Lbm4P"
 b"Ny&G>U[ZcpW6VU!z{PX?8u62s%Dg%7liFV&X{JCDivvY9C`RO^L6H0n~A1EL'Fxf>zl4C]LGi_q6,df[u00.}g82$hTElM^IW|yc%n53t^@Dv]y=V@]MBV@$"
 b"CuXe2(}lKjXVoz|=eW>WA=C)F(I>j{3ux9WAm9eCp,nH#iR|'t&ls^J;B<~}!Jr;[,<!:<yt'OZ.`iPxU'8>qFo(:$g#Z^?JIC0R%e7qAp6Qy'3UA3s7HgP3"
 b"|N`SGV=M6M/kF,yMyX|W=_fG|@{ivo-&ywhT(,kT+1`z*IAt*eEu=0=8*RRt*6}P]Vpq6;dYzsRxY5%[C:&QQ$v#zj#a~uFpTE6p`+R3]Bw<~Bi;R(%GaC#]"
 b"E4nyH<{#'C&tKZ#X,HMmnuv!/G}ABAEN~dI%q%NwO?/gE41FqH`qskuzh>qZ^i&0b9sH_<:x,i'l=@?ST4O!S42k=N4PrzH;O/h4kw2~7<>&iK.7|nZ'CF,i"
 b"Udd|V1Blrr_ftF2u2/e:oc:,zH<jhol:1@j:]>Qg`qUzg+AV49nQc67GG/U,)f]ptU#K<fpie>;gw~pAT$SD`-M@99_NmV@Sbv-wC.nlS%h`m;)eCwQ7}b$Y"
 b"N;*y|NYeDi%D*(l~^k}[zrqkdP8~9HrJ}u>x{2d-2@v([3LCm';>Abz1/!cRn1[H`Exy1~H-m2Jtp4_&L996!RlFIcu}twzT?]6h5iXz*N[rFd<Qf$8g^ZYx"
 b"(IZ(Q|GJ9EZ;S`nn1Jk0{%()KxW!AQ42k!{Dl2)|a$o0nG!unZ{9:E.!)qcNa5u}a'<#7p^VUip:|<UO!kK?;!5?$A^sr1@>G}6bmR0wrvT4mhA20_0BgXqt"
 b"{N9z$C-dt87/.Y+L7H:Rb$d{G7~C~Pe+@QX[Ko0)JF5hQL$.!IKbLS&jizN!:;d>FZ$r?=;Pn?dmK4@IUQQtYm)D^9C<_O[c2;Tb}@~4@J[KkAGQXp=P`>m!"
 b"T7*gc>s#>Vo)cBrv$Yc7!/9Kfc^(bnd}tWURnzx9?]9@CfcS%;HY78#.2=IEKqE;eEUJ1KPJ3wDb6qj1%G+2{NV+o`dwz6CtM|Q?hsh/$0^@v?B3PQdOgl3H"
 b"$DR>@y?Mi+$-N!FO::V1B@qq0<D/+9EdKqH*tW['S0z0+6_;)kLqPtT6=xHMEO@q|v(C.vv@q)T:Q^m<%F:Ng/m?LK>gzBX6x3P:A]&?A4_vPCw2<=8j'&{$"
 b"60N#jKD:aRJ`?PU.D#(E9X*aE`]AjM$80GZ:.+>VCM]|&~,^Z7[24<+Y!;mf/5~cW7gm:s<G[`)!pN/T|[UtQ]oH6i2t&*(HG4vE*,])}?Bj[+9q~yH,@I7D"
 b"~aAtk>5!n&$'Cq7/xX0WA~v`PZJTAm!|uB36MOt[=p-,eo}~_,w>3qwxqKw]-6vH8dS)+-QQ=bhzR08?[%ZV3}Bj4>3d6knRX~?']ndC@6d.NUaMg*aCjn0C"
 b"k4W+o6?8Ki>M1sdH.xoM/qiq:rlr?C4mM.X7#`#OEf^TcB/CH>dJA&mg$@%r7p9us^Ue#a0'g*KU.uO[~9stLt(F[}?h>(hfH6~1EnRXJh;BI4B^YulJ4YR("
 b"fkHY%Z,?^TUp6X<ziaBmAI%ezxd)X&5rs{*|#*I|b#dD]D8Jdx>'i.{3~(%$Mz(.+/=xVTz_Cy6-J3frSyK4x*wB%EINrU0i<Z|x[A$q?X`wuO9.s2wa8F8C"
 b"%HpR&2~pOX+G0OO{8XYAA_sCp/y?.~c;)V`]#=n&`+kY([&qenFwm~NZ66*0Zk,1nq{IVx,<YP~)0y~n:k7yk>Kl/h}11$}$lahZi*e-Ukb)*<'S_zuW!<5="
 b"J6(8^;(n&lNq^:J^S$!`efN}oOUJ:WGN~VW|#o4H+Z8#6*43L<o<>&lf2Q^d7O-xUwer4Xvm~a'^L7hbLb9P`Tn8:_irHsR8Q]=|Jmga{ZWi.D+r3_L'vV6&"
 b"0|fEW8)(hES3xN0u$[Tk<5mOR3ST1mA$jKAFQp6eI81z5bpVM7M@u_XGqNIq%kHF:p[*e,8_'N+J'O4D?r9d'OY[u#qq?V-k:NzaIU_ER<!dh~hSvj?6ttae"
 b"z8yM!#XVyj7+,G5,,pnC81I~Q:qLr;'jQLZv?s|V$w708.YVr))<4NP8cb)(G>=*(Fo.oYi+9?A~xf@M}OoKc<&B~-(?XGq1rQ_*$OD2_|72p!MtR^B.>p:3"
 b".*Ob,0IU0SwD|=y`/ZM5J$pF:xU96S9@+w!;uVpwQ0,'Yp#!+C0~5g|NX~3X1LMhL_QGe7+W'yhShrD23n9B%_)rI`Fe@$|FqEWc@%}^S[cOQ`ibpWYtF;w*"
 b"T!lp<XC=EP##Gw%D/sbm^.$v9BvRmMoqBJ/4yv-3U;5Rvxx4t[xx#{&A>Dg;2wn]v:s9uX=?ZE-[r?L<^6RwcC&Yl=Zq_Wg}o[Tx>x}uw;O;Jn)%E&xCpmYY"
 b"NqGf$;lm](GyH<F-HR_(Sky0[]8}<U<|>XSh_5.4#Xw}u;vtjfInxBuG>l}41S(Z*KWXSM79=RQLy^FKtg@LuaH&+wH/a*[eLQ/J0}Owa]q@gU(USk^NG4-K"
 b"4d[a-FP-?~?$-e,wi57,HxQKGo`|GoT_Sh+K)D=sDyU1K}vC(H[^5R-N|9wPX$|4de^wezJ3Mu82Xa<WIjJ@wra1#nl8B``.3v)mH~B)NXY~6LRc$J`aMrz2"
 b"^+EM*lQ[otU%Xd;^8f27{n_d(FYLWyyTLO)e*v$5~o5>|376zC9{F[Ktj/RS8ZcA3Z*68i_!e7`=WK:=~VA<qRlaNEICb2i!A6;E2A]i82ac@poz4rg'DH?}"
 b"'-GgSRjM:>1V+L|2]c}uSYQd0~1_]LbBb2'}r9V]uaCuXjmAC]uzTb::.v7z-^u~}VZN,8^(sMzPNjOH,a/qNeVbv5Wb}`@nBf)YN`zKdn|C#[(D4@JJn>V<"
 b"rK]WEM2F4RbZC<BXfm]j[Lf1h#M,$YKpi#Grrxyp}&-yr8s1`Agj/Ec3AsQ{ac8o*o^<O7j+muxV<AP22X0]sw&wO.]~6N)CEK_y@GnH'6)WScm=6<8HlhY3"
 b"hF],rJS#Fk1gONq5eR87t_p^.qVw>YQrn`#:Zk|`&Vh`cLx)_A=wIthEfq>v`*n|_XSw!:YLABYf*De9943YY6gd^]:#9[WaEU;crfGpU}E@^F(D46w'qD}/"
 b"p~^HAJ7N#{3C:nVPLy>8`r&PVFLZHDw3S3`lT);C%{Ul/NT|8*NA83k;#JCk/Qt3&0J%r.=hFBN=5/$?h^I!Fv:siAl]CfAhho?B$Z<=]HiITo*8_{qS7CZz"
 b"R;vp*0+{d=3t^IWtGi^#54514+pz;f'WsFdA#OYl<EwsPmVT,X[xbNk=Ms(Rw*4;A/c+h~7]A!2jLMM[FOoov)d`y26feR`kj{+:VjArCpQ#2!zE]wWDBB=`"
 b"o~;tU_iFK!{wjp)%Y>)jU<^q6S&,pqIwjlaf><*,ZA<>kZ,Q|0]eC|dRmpv`dBaLl~:C_g8M?gRjODNLf3n6Fe:54fMpK,lZimcPzL&5a{*?S*10Hxjdtn8,"
 b"!)%A/nud@@9INVIP[GA7<]WyT0^$y(}0aUD^L8V5P6.1UbE3qz`E}UCbr9#VJ{VWm(wzv=1Ubfw~u9vc_kwP5!RGa5aBI#fii/tB!Did.3qik/awyd`x7;Tt"
 b"i-=o!%bsr>1j|h@U3390<WVnUC[B9wK'khCK1MC-2h-7TW{0z75hl-}4y[QW23$Ba{,/^;SP~14nz3h]I(*0Z{^y5#ejS;fTCr;{w4>-}'1l$e=y@uB!Omy0"
 b";CfUeJXPU_,9uhGYX1O<pa87'z=0V<'e1;*P`2Dix?Dxo`{_}wUw_CuBO}t!y,0M(?5&",
 [1, 2, 1, 2, 1, 1, 1, 2, 1, 2, 2, 2, 3, 2, 3, 4, 7, 13, 23, 22, 31, 42, 64, 81, 105, 142, 164, 211, 253, 294, 347, 404, 343, 296, 260, 237, 183, 144, 90, 84, 59, 39, 32, 25, 21, 14, 9, 3, 3, 2, 2, 3, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2])

def dot(x,y): return sum(a*b for a,b in zip(x,y))
def tanh(x): return 2/(1+2.718281828**(-2*x))-1

# One duration and two pitch targets per phone. Each frame is 5 ms.
def plan(ws,punc):
  ps = phones(ws)
  spans,pitch,beats = [],[],[]
  for i,(c,b,e,s,last,weak,peak,j) in enumerate(ps):
    l = ps[i-1][0] if i else 0
    d = len(ps)-1-i
    r = ps[i+1][0] if d else 0
    q = punc=='?'
    g = (b,e,s,last,weak,peak,j==0,i/len(ps)-.5,1/(1+i*.4),1/(1+d*.4),
         d<3,q,q/(1+d*.3),P[c] in V,1)
    h = [tanh((x+y+z+dot(g,t))/16) for x,y,z,*t in zip(H[c],H[41+l],H[82+r],*H[123:-3])]
    logdur,a,u = [dot(h,k)/16 for k in H[-3:]]
    n = max(7,min(47,round(16*2**(logdur/1.7)*(1-.14*weak)+1.5)))
    if P[c]=='v': n += 4
    if P[c]=='t': n = max(8,round(n*.77))
    spans.append((l,c,r,b,e,s,n,weak))
    if peak and not weak: beats.append((len(pitch)+n*.47,(1j**(j*1.38)).real))
    pitch.extend(a+(u-a)*((k+.5)/n-.26)*2 for k in range(n))

  size = len(pitch)
  for _ in range(3):
    x = pitch[:1]*6+pitch+pitch[-1:]*6
    pitch = [sum(x[j:j+13])/13 for j in range(size)]
  for j,y in beats:
    for k in range(max(0,int(j)-61),min(size,int(j)+62)):
      pitch[k] += (.18+.41*y)*2.71828**(-((k-j)/25)**2)
  return spans,pitch

def predict(l,c,r,b,e,s,d,t):
  rows = (A[c],A[41+c],A[82+c],A[123+l],A[164+r],*A[205:])
  h = [tanh((x+y*t+w*t*t+u*(1-t)**2/4+v*(1+t)**2/4+.65*(b*a+e*f+s*g)+d*m+j)*2.2/15)
       for x,y,w,u,v,a,f,g,m,j in zip(*rows)]
  h = [tanh(dot(row,h)*1.45/15) for row in U]
  return [dot(row,h)*1.7/15 for row in O]

# Adjust the 40 log bands for consonant releases and vowel formants.
EQ = [-120,-95,-64,-34,-4,17,33,50,66,77,84,93,102,109,112,113,116,118,119,119,
      121,124,126,129,135,140,145,149,148,147,146,146,146,129,102,89,69,57,48,34]

def spectrum(c,t,s,out):
  v = 0 if c in 'psSktTfhB' else min(1,max(0,(out[0]/7+.5)*1.14-.066))
  x = [a-min((i+1)*.39+1.75,6.3)+EQ[i]*.0084 for i,a in enumerate(out[1:])]
  y = x[:1]*4+x+x[-1:]*4
  gain = .95 if c in 'ptkdbgfThvD' else .15 if c in 'szSZBC' else .08 if c in 'mnlN' else 0
  gain -= .35*(s<0)
  x = [a+gain+.235*(a-sum(y[i:i+9])/9) for i,a in enumerate(x)]
  if c in 'szS': x = [a+.27 for a in x]
  if c in 'nm':
    v = .95
    x = [a+(.32 if i<4 else .28 if i>11 else .45) for i,a in enumerate(x)]
  if c=='a': x[4:11] = [a+b for a,b in zip(x[4:11],[-.61,-.65,-.02,.97,1.4,.86,.28])]
  if c=='e': x[5:8] = [a+.23 for a in x[5:8]]
  if c in 'bdg':
    release = max(-.5,.93-8*abs(t-.78))
    lo,hi = (.51,-.41) if c=='d' else (-.47,.38)
    x = [a+release+(lo if i<5 else hi if i>11 else 0) for i,a in enumerate(x)]
  if c in 'pb':
    x = [a+max(0,1-5*abs(t-.68))*(1.2 if 5<i<14 else -1 if i>17 else .38)
         for i,a in enumerate(x)]
  if c in 'pk': x = [a+max(-.65,1.02-8*abs(t-.68)) for a in x]
  if c=='p': x = [a+(-.6 if 3<=i<12 else .58) for i,a in enumerate(x)]
  if c=='v':
    h = max(0,1-5*(t-.5)**2)
    v = min(v,1-.38*h)
    x = [a-.28*h if i<6 else max(a,-5.2-((i-32)/10)**2+3.8*(h-1)) for i,a in enumerate(x)]
  if c in 'Ii': x = [a+(.53 if i<5 else -.42 if i>10 else -.3) for i,a in enumerate(x)]
  if c=='T': x[26:] = [a+.42 for a in x[26:]]
  if c=='t':
    g = max(-5,-27*abs(t-.57))
    x[:8] = [a+.3 for a in x[:8]]
    x[8:] = [min(a+g*.18+.25,-1.72+g) for a in x[8:]]
    x[24:] = [max(a,g-1.86-max(0,36-i)*.07) for i,a in enumerate(x[24:],24)]
  return v,x,(sum(4**a for a in x)**.5+.3)**(-.15)

def phrase(ws,punc):
  spans,pitch = plan(ws,punc)
  i = 0
  for l,c,r,b,e,s,n,weak in spans:
    # Approximate log2(n/17) on a small interval around 1.
    g,j = n/17,0
    while g<.7: g*=2; j-=1
    while g>1.4: g/=2; j+=1
    d = .46*(j+2.88539*(g-1)/(g+1))
    for k in range(n):
      t = (k+.5)/n
      left = len(pitch)-i
      f = 179+pitch[i]*20+4*(1j**(i*.036)).imag
      f += max(0,1-left/69)**1.6*(49 if punc=='?' else 24 if punc==',' else -8)
      v,x,rms = spectrum(P[c],t,s,predict(l,c,r,b,e,s,d,t*2-1))
      rms *= .87+.19*(1j**(i*.029)).imag**2
      rms *= (1-.24*weak+.094*pitch[i]+.1*s)
      yield min(259,max(117,f)),v,x,rms*(1-.55*max(0,1-left/32)**2)
      i += 1

def frames(text):
  pause = (183,0,None,0)
  yield from [pause]*20
  found = False
  for ws,punc in phrases(text):
    found = True
    yield from phrase(ws,punc)
    yield from [pause]*(31 if punc in ',;:' else 57)
  if not found: raise ValueError('expected English text or digits')

# 256-point FFT. Reuse the bit reversal and twiddles for every frame.
rev = [int(f'{i:08b}'[::-1],2) for i in range(256)]
stages = [[1j**(i*2/n) for i in range(n)] for n in (1,2,4,8,16,32,64,128)]
window = [(1j**(i/128)).imag for i in range(256)]

def fft(x):
  y = [x[i] for i in rev]
  for roots in stages:
    n = len(roots)
    for j in range(0,256,2*n):
      for i,z in enumerate(roots,j):
        a,b = y[i],z*y[i+n]
        y[i],y[i+n] = a+b,a-b
  return y

def bands():
  edges = [*range(0,3201,100),3500,3800,4150,4600,5200,5900,6700,7600,8000]
  i = 0
  for j in range(129):
    f = 16000*j/256
    while edges[i+1]<f: i += 1
    a = (f-edges[i])/(edges[i+1]-edges[i])
    yield i,1-a,a,.998-min(.31,.30*(f/3500)**2)-.54*min(1,(f/4800)**2)

bins = list(bands())

def filter_frame(w,prev,x,nxt,v):
  x = [a*.30+b*.4+c*.30 for a,b,c in zip(prev or x,x,nxt or x)]
  x = [x[0]-2]+x+[x[-1]-1.6]
  g = [x[i]*l+x[i+1]*h for i,l,h,_ in bins]
  # Fold the real cepstrum to get a minimum-phase filter.
  cep = fft(g+g[-2:0:-1])
  env = fft([cep[0]/256]+[m.real/128 for m in cep[1:128]]+[cep[128]/256]+[0]*127)
  sig = fft([a*b for a,b in zip(window,w)])
  band = [0]
  for i in range(1,129):
    a,b = sig[i],sig[-i].conjugate()
    q = bins[i][3]*v**.73
    band.append(((a+b)*q**.5-1j*(a-b)*(1-q)**.5)*2**env[i])
  return fft(band+[h.conjugate() for h in band[-2:0:-1]])

def speak(text):
  """Return signed 16-bit little-endian mono PCM at 16 kHz."""
  z,phase,step = 123,0,1
  w,y = [0j]*128,[0.]*256
  buf = []
  out = bytearray()
  for f,v,x,r in frames(text):
    buf = (buf+[(f,v,x,r)])[-4:]
    # Pack pulses and noise into the real and imaginary channels.
    for _ in range(80):
      z = z*48271%2147483647
      w.append((z/1073741824-1)*1.73205j)
      phase += f/16000
      if phase>=step:
        phase -= step
        step = 1+.008*(z/1073741824-1)
        t = phase*16000/f
        a = (16000/f)**.5*(.90+.20*z/2147483648)
        w[-1] += a*(1-t)
        w[-2] += a*t
    if len(buf)<3: continue
    _,v,x,r = buf[-3]
    if x:
      cur = filter_frame(w,buf[0][2],x,buf[-2][2],v)
      for i,a in enumerate(window): y[i] += a*cur[-i].real*r*80/256**2
    for a in y[:80]:
      a *= 1.74
      a = min(.995,max(-.995,a/(1+.18*a*a)))
      out.extend(int(a*31700).to_bytes(2,'little',signed=True))
    y = y[80:]+[0.]*80
    w = w[80:]
  return bytes(out)

def save(pcm):
  def u32(n): return n.to_bytes(4,'little')
  header = (b'RIFF'+u32(len(pcm)+36)+b'WAVEfmt '+u32(16)+b'\x01\0\x01\0'
            +u32(16000)+u32(32000)+b'\x02\0\x10\0data'+u32(len(pcm)))
  i = 0
  while True:
    name = 'voice'+(str(i) if i else '')+'.wav'
    try:
      with open(name,'xb') as f:
        f.write(header)
        f.write(pcm)
      return name
    except FileExistsError:
      i += 1

if __name__=='__main__':
  try:
    with open(0,'rb',closefd=False) as stdin:
      text = input('> ') if stdin.isatty() else stdin.read().decode()
    print(save(speak(text)))
  except (ValueError,EOFError) as error:
    raise SystemExit(str(error) or 'expected English text or digits')
