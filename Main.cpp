#include <juce_audio_utils/juce_audio_utils.h>
using namespace juce;
static const char* IDS[] = {"speed","natural","vibrato","strength","tolerance","formant","in","out","scale","key","manual","keepform","bypass"};

struct Proc : AudioProcessor {
    static constexpr int N = 32768, M = N - 1, H = 300;
    AudioProcessorValueTreeState p;
    std::vector<float> in[2], out[2], mono, win, d;
    long long n = 0; double sr = 44100, mark = 0, ana = 0;
    int maxP = 551, lat = 2204, per = 256, held = -1;
    float ratio = 1, form = 1, corr = 0, avg = 0, phase = 0;
    std::atomic<float> hIn[H], hOut[H], level{0}; std::atomic<int> hPos{0};

    Proc() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo())
                                             .withOutput("Out", AudioChannelSet::stereo())),
             p(*this, nullptr, "s", layout()) { for (int i=0;i<H;++i) hIn[i]=hOut[i]=0; }

    static AudioProcessorValueTreeState::ParameterLayout layout() {
        AudioProcessorValueTreeState::ParameterLayout l;
        auto f = [&](const char* id, const char* nm, float lo, float hi, float def) {
            l.add(std::make_unique<AudioParameterFloat>(ParameterID{id,1}, nm, lo, hi, def)); };
        f(IDS[0],"Retune Speed",0,100,0); f(IDS[1],"Natural",0,100,0); f(IDS[2],"Vibrato",0,100,0);
        f(IDS[3],"Strength",0,100,100); f(IDS[4],"Tolerance",0,100,0); f(IDS[5],"Formant",-12,12,0);
        f(IDS[6],"Input dB",-24,24,0); f(IDS[7],"Output dB",-24,24,0);
        l.add(std::make_unique<AudioParameterChoice>(ParameterID{"scale",1},"Scale",StringArray{"Major","Minor","Chromatic"},0));
        l.add(std::make_unique<AudioParameterChoice>(ParameterID{"key",1},"Key",StringArray{"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"},0));
        l.add(std::make_unique<AudioParameterBool>(ParameterID{"manual",1},"Manual (MIDI)",false));
        l.add(std::make_unique<AudioParameterBool>(ParameterID{"keepform",1},"Keep Formant",true));
        l.add(std::make_unique<AudioParameterBool>(ParameterID{"bypass",1},"Bypass",false));
        return l;
    }
    float v(const char* id) const { return p.getRawParameterValue(id)->load(); }

    void prepareToPlay(double s, int) override {
        sr = s; maxP = jmin(2400, int(sr/80)); lat = 4*maxP; setLatencySamples(lat);
        for (int c=0;c<2;++c) { in[c].assign(N,0); out[c].assign(N,0); }
        mono.assign(N,0); d.assign(maxP+1,0); n = 0; mark = ana = 0; per = 256; ratio = form = 1; corr = 0;
    }
    void releaseResources() override {}

    float target(float m) const {
        if (v("manual") > .5f) return held < 0 ? m : float(held);
        static const int masks[] = {0xAB5, 0x5AD, 0xFFF};
        int mask = masks[int(v("scale"))], key = int(v("key")); float best = m, dist = 99;
        for (int k = int(m)-3; k <= int(m)+3; ++k)
            if ((mask >> ((k - key + 120) % 12)) & 1)
                if (std::abs(k-m) < dist) { dist = std::abs(k-m); best = float(k); }
        return best;
    }

    void analyse() { // YIN pitch detector
        int minP = int(sr/1000), W = maxP, found = 0; long long s = n - 2*maxP;
        float sum = 0; d[0] = 1;
        for (int t=1;t<=maxP;++t) {
            float e = 0;
            for (int i=0;i<W;++i) { float x = mono[(s+i)&M] - mono[(s+i+t)&M]; e += x*x; }
            sum += e; d[t] = sum > 0 ? e*t/sum : 1;
        }
        for (int t=jmax(2,minP); t<maxP; ++t)
            if (d[t] < .15f) { while (t+1<maxP && d[t+1]<d[t]) ++t; found = t; break; }
        float m = 0, om = 0;
        if (found) {
            float a=d[found-1], b=d[found], c=d[found+1], den=a-2*b+c;
            float T = found + (den != 0 ? .5f*(a-c)/den : 0);
            m = 69 + 12*std::log2(float(sr)/T/440);
            if (std::abs(m-avg) > 1) avg = m; else avg += .08f*(m-avg);
            float tg = target(avg), want = 0;
            if (std::abs(tg-avg)*100 > v("tolerance"))
                want = (tg - m + v("natural")*.01f*(m - avg)) * v("strength")*.01f;
            float ms = v("speed"), k = ms < 1 ? 1 : 1 - std::exp(-256.f/float(sr*ms*.001));
            corr += k*(want - corr);
            phase += MathConstants<float>::twoPi*5.5f*256/float(sr);
            float shift = corr + .5f*v("vibrato")*.01f*std::sin(phase);
            om = m + shift; per = found; ratio = jlimit(.5f,2.f,std::pow(2.f,shift/12));
            form = v("keepform") > .5f ? std::pow(2.f, v("formant")/12) : ratio;
        } else { per = 256; ratio = form = 1; corr = 0; }
        int h = hPos; hIn[h] = m; hOut[h] = om; hPos = (h+1) % H;
    }

    void grain() { // PSOLA: pitch-synchronous overlap-add
        int P = jmin(per, maxP);
        if (std::abs(mark - ana) > 4*maxP) ana = mark;
        while (ana < mark - P*.5) ana += P;
        while (ana > mark + P*.5) ana -= P;
        for (int i=-P;i<=P;++i) {
            float w = (.5f + .5f*std::cos(MathConstants<float>::pi*i/P)) / ratio;
            double r = ana + i*double(form); long long r0 = (long long) std::floor(r); float fr = float(r - r0);
            long long o = (long long) mark + i;
            if (o < 0 || r0 < 0) continue;
            for (int c=0;c<2;++c) out[c][o&M] += w*(in[c][r0&M]*(1-fr) + in[c][(r0+1)&M]*fr);
        }
        mark += P/double(ratio);
    }

    void processBlock(AudioBuffer<float>& b, MidiBuffer& midi) override {
        ScopedNoDenormals nd;
        for (const auto x : midi) { auto msg = x.getMessage();
            if (msg.isNoteOn()) held = msg.getNoteNumber();
            else if (msg.isNoteOff() && msg.getNoteNumber()==held) held = -1; }
        float gi = Decibels::decibelsToGain(v("in")), go = Decibels::decibelsToGain(v("out")), pk = 0;
        bool by = v("bypass") > .5f; int ch = jmin(2, b.getNumChannels());
        for (int s=0;s<b.getNumSamples();++s) {
            for (int c=0;c<2;++c) in[c][n&M] = b.getSample(jmin(c,ch-1), s)*gi;
            mono[n&M] = .5f*(in[0][n&M] + in[1][n&M]); ++n;
            if (n % 256 == 0 && n > 3*maxP) analyse();
            while (mark + 3*maxP <= n) grain();
            long long r = n - 1 - lat;
            for (int c=0;c<ch;++c) {
                float y = 0;
                if (r >= 0) y = (by ? in[c][r&M] : out[c][r&M]*go);
                b.setSample(c, s, y); pk = jmax(pk, std::abs(y));
            }
            if (r >= 0) out[0][r&M] = out[1][r&M] = 0;
        }
        level = jmax(pk, level.load()*.85f);
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "A-BOT Autotune"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
    void getStateInformation(MemoryBlock& m) override { if (auto x = p.copyState().createXml()) copyXmlToBinary(*x, m); }
    void setStateInformation(const void* data, int size) override {
        if (auto x = getXmlFromBinary(data, size)) p.replaceState(ValueTree::fromXml(*x)); }
};

const Colour orange(0xffff5a28), steel(0xff7fa7c9), panel(0xff2a1d19);

struct Look : LookAndFeel_V4 {
    Look() {
        setColour(TextButton::buttonColourId, panel); setColour(TextButton::buttonOnColourId, Colour(0xffb3311a));
        setColour(ComboBox::backgroundColourId, panel); setColour(Slider::textBoxOutlineColourId, Colours::transparentBlack);
        setColour(Slider::thumbColourId, orange); setColour(Slider::trackColourId, Colour(0xff6b1a12));
    }
    void drawRotarySlider(Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override {
        auto c = Rectangle<int>(x,y,w,h).toFloat().getCentre(); float r = jmin(w,h)*.5f - 6, a = a0 + pos*(a1-a0);
        Path arc; arc.addCentredArc(c.x,c.y,r+3,r+3,0,a0,a,true);
        for (int i=3;i>0;--i) { g.setColour(orange.withAlpha(.12f)); g.strokePath(arc, PathStrokeType(4.f+i*4)); }
        g.setColour(orange); g.strokePath(arc, PathStrokeType(3.5f));
        g.setColour(Colours::black.withAlpha(.6f)); g.fillEllipse(c.x-r*.9f+3, c.y-r*.9f+5, r*1.8f, r*1.8f);
        g.setGradientFill(ColourGradient(Colour(0xff8a7a72), c.x-r, c.y-r, Colour(0xff241c1a), c.x+r, c.y+r, false));
        g.fillEllipse(c.x-r*.85f, c.y-r*.85f, r*1.7f, r*1.7f);
        for (float q=r*.75f;q>3;q-=3) { g.setColour(Colours::white.withAlpha(.07f)); g.drawEllipse(c.x-q,c.y-q,q*2,q*2,1); }
        g.setColour(Colour(0xffffd2c0)); g.drawLine({c.getPointOnCircumference(r*.3f,a), c.getPointOnCircumference(r*.8f,a)}, 2.5f);
    }
};

struct Editor : AudioProcessorEditor, Timer {
    using APVTS = AudioProcessorValueTreeState;
    Proc& a; Look look; Slider k[8]; ComboBox scale, key;
    TextButton hard{"HARD"}, med{"MEDIUM"}, nat{"NATURAL"}, mode{"MANUAL (MIDI)"}, keep{"FORMANT"}, power{"BYPASS"};
    std::vector<std::unique_ptr<APVTS::SliderAttachment>> sa;
    std::unique_ptr<APVTS::ComboBoxAttachment> c1, c2;
    std::unique_ptr<APVTS::ButtonAttachment> b1, b2, b3;
    const Rectangle<int> at[8] = {{20,330,120,135},{150,330,120,135},{280,330,120,135},{690,325,110,110},
                                  {690,455,110,110},{420,480,250,40},{20,500,190,60},{220,500,190,60}};

    Image bg; float tick = 0, glow = 0, peak = -48;
    void makeBg() {
        bg = Image(Image::ARGB, 900, 580, true); Graphics g(bg); Random r(7);
        g.setGradientFill(ColourGradient(Colour(0xff6b4636),0,0,Colour(0xff1b1210),600,580,false)); g.fillAll();
        for (int i=0;i<9000;++i) { // brushed metal and scratches
            g.setColour((r.nextBool() ? Colours::white : Colours::black).withAlpha(r.nextFloat()*.12f));
            g.fillRect(r.nextFloat()*900, r.nextFloat()*580, 4+r.nextFloat()*60, 1.f); }
        for (int i=0;i<1400;++i) { // rust
            g.setColour(Colour(r.nextBool() ? 0xffa8481c : 0xff2a0f08).withAlpha(.18f));
            float z = 1+r.nextFloat()*5; g.fillEllipse(r.nextFloat()*900, r.nextFloat()*580, z, z*.6f); }
        for (int y=318;y<562;y+=6) for (int x=14;x<400;x+=6) { // carbon weave
            g.setColour(((x+y)/6)%2 ? Colours::black.withAlpha(.35f) : Colours::white.withAlpha(.05f)); g.fillRect(x,y,5,5); }
        auto bevel = [&](Rectangle<float> a) {
            g.setColour(Colours::black.withAlpha(.8f)); g.drawRoundedRectangle(a.expanded(4),14,6);
            g.setGradientFill(ColourGradient(Colour(0xffd8a890),a.getX(),a.getY(),Colour(0xff3a221a),a.getRight(),a.getBottom(),false));
            g.drawRoundedRectangle(a.expanded(7),16,2.5f); };
        bevel({20,60,790,250}); bevel({832,60,46,492}); bevel({8,8,884,564});
        for (auto pt : {Point<float>(22,22),{878,22},{22,558},{878,558},{410,558},{680,320}}) {
            g.setGradientFill(ColourGradient(Colour(0xffe0c0b0),pt.x-5,pt.y-5,Colour(0xff201010),pt.x+5,pt.y+5,false));
            g.fillEllipse(pt.x-6,pt.y-6,12,12); g.setColour(Colours::black); g.drawLine(pt.x-3,pt.y+3,pt.x+3,pt.y-3,1.5f); }
    }

    Editor(Proc& pr) : AudioProcessorEditor(pr), a(pr) {
        setLookAndFeel(&look);
        for (int i=0;i<8;++i) {
            k[i].setSliderStyle(i==5 ? Slider::LinearHorizontal : Slider::RotaryHorizontalVerticalDrag);
            k[i].setTextBoxStyle(Slider::TextBoxBelow, false, 70, 16); addAndMakeVisible(k[i]);
            sa.push_back(std::make_unique<APVTS::SliderAttachment>(a.p, IDS[i], k[i])); k[i].setBounds(at[i]);
        }
        scale.addItemList({"Major","Minor","Chromatic"},1); key.addItemList({"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"},1);
        for (Component* c : std::initializer_list<Component*>{&scale,&key,&hard,&med,&nat,&mode,&keep,&power}) addAndMakeVisible(c);
        c1 = std::make_unique<APVTS::ComboBoxAttachment>(a.p,"scale",scale);
        c2 = std::make_unique<APVTS::ComboBoxAttachment>(a.p,"key",key);
        mode.setClickingTogglesState(true); keep.setClickingTogglesState(true); power.setClickingTogglesState(true);
        b1 = std::make_unique<APVTS::ButtonAttachment>(a.p,"manual",mode);
        b2 = std::make_unique<APVTS::ButtonAttachment>(a.p,"keepform",keep);
        b3 = std::make_unique<APVTS::ButtonAttachment>(a.p,"bypass",power);
        scale.setBounds(420,340,150,30); key.setBounds(580,340,90,30);
        hard.setBounds(420,385,80,30); med.setBounds(505,385,80,30); nat.setBounds(590,385,80,30);
        mode.setBounds(420,425,120,30); keep.setBounds(550,425,120,30); power.setBounds(780,18,90,28);
        hard.onClick = [this]{ preset(0,0); }; med.onClick = [this]{ preset(25,30); }; nat.onClick = [this]{ preset(70,70); };
        makeBg(); setSize(900,580); startTimerHz(30);
    }
    ~Editor() override { setLookAndFeel(nullptr); }
    void preset(double s, double n) { k[0].setValue(s); k[1].setValue(n); }
    void timerCallback() override {
        tick += 1/30.f; float lv = a.level.load(), db = Decibels::gainToDecibels(lv, -48.f);
        glow += (jmin(1.f, lv*3) - glow)*.3f; peak = jmax(db, peak - .6f);
        float sp = float(k[0].getValue()), n = float(k[1].getValue());
        auto near_ = [&](float x, float y) { return std::abs(sp-x) < 1 && std::abs(n-y) < 1; };
        hard.setToggleState(near_(0,0), dontSendNotification); med.setToggleState(near_(25,30), dontSendNotification);
        nat.setToggleState(near_(70,70), dontSendNotification); repaint(); }

    void paint(Graphics& g) override {
        g.drawImageAt(bg, 0, 0);
        float pulse = .5f + .5f*std::sin(tick*2.5f), lit = jmin(1.f, .35f + .2f*pulse + glow);
        for (auto rc : {Rectangle<float>(30,50,190,3),{520,50,230,3},{12,90,4,120},{884,90,4,120},{420,545,240,3}}) {
            g.setColour(orange.withAlpha(lit*.25f)); g.fillRoundedRectangle(rc.expanded(5),6);
            g.setColour(orange.withAlpha(lit)); g.fillRoundedRectangle(rc,2); }
        g.setFont(FontOptions(30, Font::bold)); g.drawText("A-BOT Autotune", 230,12,300,36, Justification::left);
        g.setColour(Colours::lightgrey); g.drawText("ROBOTONE", 30,12,200,36, Justification::left);
        Rectangle<float> s(20,60,790,250); g.setColour(Colour(0xff0e1a26)); g.fillRoundedRectangle(s,10);
        auto yOf = [&](float m) { return jmap(jlimit(48.f,84.f,m), 48.f,84.f, s.getBottom()-8, s.getY()+8); };
        g.setFont(FontOptions(12));
        for (int m=60;m<=72;m+=12) { g.setColour(steel.withAlpha(.3f)); g.drawHorizontalLine(int(yOf(float(m))), s.getX(), s.getRight());
            g.setColour(steel); g.drawText(m==60 ? "C4" : "C5", 26, int(yOf(float(m)))-14, 30, 14, Justification::left); }
        for (int line=0;line<2;++line) {
            Path path; bool down = false; int start = a.hPos;
            for (int i=0;i<Proc::H;++i) {
                int j = (start+i) % Proc::H; float m = line ? a.hOut[j].load() : a.hIn[j].load();
                if (m <= 0) { down = false; continue; }
                float x = s.getX() + i*s.getWidth()/Proc::H;
                if (down) path.lineTo(x,yOf(m)); else path.startNewSubPath(x,yOf(m));
                down = true;
            }
            auto col = line ? orange : steel;
            for (int w=3;w>0;--w) { g.setColour(col.withAlpha(.08f + glow*.08f)); g.strokePath(path, PathStrokeType(3.f+w*4)); }
            g.setColour(col); g.strokePath(path, PathStrokeType(line ? 3.f : 1.5f));
        }
        float bx = s.getX() + std::fmod(tick*160, s.getWidth()-60);
        g.setGradientFill(ColourGradient(Colours::transparentBlack,bx,0,orange.withAlpha(.22f),bx+60,0,false));
        g.fillRect(bx, s.getY(), 60.f, s.getHeight());
        g.setColour(Colours::white.withAlpha(.04f)); for (float y=s.getY();y<s.getBottom();y+=4) g.drawHorizontalLine(int(y), s.getX(), s.getRight());
        float db = Decibels::gainToDecibels(a.level.load(), -48.f);
        for (int i=0;i<48;++i) { bool lit = i-48 < db;
            g.setColour((i>40 ? orange : i>24 ? Colours::limegreen : Colours::teal).withAlpha(lit ? 1.f : .15f));
            g.fillRect(840, 540-i*10, 30, 7); }
        g.setColour(Colours::white); g.fillRect(840.f, 70 + jlimit(0.f,470.f,-peak*10), 30.f, 2.f);
        g.setColour(Colours::lightgrey); g.setFont(FontOptions(13, Font::bold));
        const char* names[] = {"RETUNE SPEED","NATURAL","VIBRATO","STRENGTH","TOLERANCE","FORMANT","IN dB","OUT dB"};
        for (int i=0;i<8;++i) g.drawText(names[i], at[i].getX(), at[i].getY()-14, at[i].getWidth(), 14, Justification::centred);
    }
};
AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
