import ROOT
import cmsstyle as CMS
from array import array

PALLETE = [
        ROOT.TColor.GetColor("#5790fc"),
        ROOT.TColor.GetColor("#f89c20"),
        ROOT.TColor.GetColor("#e42536"),
        ROOT.TColor.GetColor("#964a8b"),
        ROOT.TColor.GetColor("#9c9ca1"),
        ROOT.TColor.GetColor("#7a21dd")
]

PALLETE_LONG = [
        ROOT.TColor.GetColor("#3f90da"),
        ROOT.TColor.GetColor("#ffa90e"),
        ROOT.TColor.GetColor("#bd1f01"),
        ROOT.TColor.GetColor("#94a4a2"),
        ROOT.TColor.GetColor("#832db6"),
        ROOT.TColor.GetColor("#a96b59"),
        ROOT.TColor.GetColor("#e76300"),
        ROOT.TColor.GetColor("#b9ac70"),
        ROOT.TColor.GetColor("#717581"),
        ROOT.TColor.GetColor("#92dadd")
]

class KinematicCanvas():
    def __init__(self, hists, config, ref=None):
        super().__init__()

        if abs(config["xRange"][0]) == abs(config["xRange"][1]):
            # xRange is symmetric, no need to handle overflow
            # Sumw2 should be called for error calculation
            if ref is not None:
                ref.Sumw2()
            for hist in hists.values():
                hist.Sumw2()
        else:
            # Get overflow and add to the last bin
            if ref is not None:
                last_bin = ref.FindBin(config["xRange"][-1])
                overflow, overflow_err = 0., 0.
                for idx in range(last_bin+1, ref.GetNbinsX()+1):
                    overflow += ref.GetBinContent(idx)
                    overflow_err += ref.GetBinError(idx)**2
                overflow_err = ROOT.TMath.Sqrt(overflow_err)
                ref.SetBinContent(last_bin, ref.GetBinContent(last_bin)+overflow)
                ref.SetBinError(last_bin, ROOT.TMath.Sqrt(ref.GetBinError(last_bin)**2 + overflow_err**2))

            for hist in hists.values():
                last_bin = hist.FindBin(config["xRange"][-1])
                overflow, overflow_err = 0., 0.
                for idx in range(last_bin+1, hist.GetNbinsX()+1):
                    overflow += hist.GetBinContent(idx)
                    overflow_err += hist.GetBinError(idx)**2
                overflow_err = ROOT.TMath.Sqrt(overflow_err)
                hist.SetBinContent(last_bin, hist.GetBinContent(last_bin)+overflow)
                hist.SetBinError(last_bin, ROOT.TMath.Sqrt(hist.GetBinError(last_bin)**2 + overflow_err**2))
        
        self.ref = ref
        self.hists = hists
        self.ref_line = ROOT.TLine(config["xRange"][0], 1., config["xRange"][-1], 1.)

        if len(hists) > 6:
            self.PALLETE = PALLETE_LONG
        else:
            self.PALLETE = PALLETE

        # Set histogram binning
        if "rebin" in config.keys():
            self.ref.Rebin(config["rebin"])
            for hist in self.hists.values():
                hist.Rebin(config["rebin"])
        elif len(config["xRange"]) > 2:
            # Create variable binning array from config
            bins = array('d', config["xRange"])
            # Rebin histograms with variable bin sizes
            self.ref = self.ref.Rebin(len(bins)-1, self.ref.GetName()+"_rebin", bins)
            for name, hist in self.hists.items():
                self.hists[name] = hist.Rebin(len(bins)-1, hist.GetName()+"_rebin", bins)
        else:
            pass

        # if "ref" exists, make ratio histograms
        if ref is not None:
            self.ratio_hists = {}
            for name, hist in self.hists.items():
                self.ratio_hists[name] = hist.Clone(f"{name}_ratio")
                self.ratio_hists[name].Divide(self.ref)
        
        ymin, ymax = 0, ref.GetMaximum()*2
        if "logy" in config.keys() and config['logy']:
            if ref.GetMinimum() > 0:
                ymin = ref.GetMinimum()*0.5
            else:
                ymin = 1.
            ymax = ref.GetMaximum()*1e3

        # make canvas
        CMS.SetEnergy(13.6)
        CMS.SetLumi("")
        CMS.SetExtraText("Simulation Preliminary")
        self.canv = CMS.cmsDiCanvas("", 
                                    config["xRange"][0], config["xRange"][-1], 
                                    ymin, ymax, 
                                    config["yRange"][0], config["yRange"][1], 
                                    config["xTitle"], config["yTitle"], 
                                    config["ratioTitle"], 
                                    square=True, 
                                    iPos=11, 
                                    extraSpace=0)
        if "logy" in config.keys() and config['logy']:
            self.canv.cd(1).SetLogy()
        self.leg = CMS.cmsLeg(0.7, 0.89 - 0.05 * 7, 0.99, 0.89, textSize=0.04, columns=1)

    def drawKinematicPad(self):
        self.canv.cd(1)
        CMS.GetcmsCanvasHist(self.canv.GetPad(1)).GetYaxis().SetMaxDigits(3)
        CMS.cmsDraw(self.ref, "PLE", fcolor=ROOT.kWhite, lcolor=ROOT.kBlack, lwidth=2, mcolor=ROOT.kBlack, msize=1.)
        self.leg.AddEntry(self.ref, "LEGACY", "PLE")
        for idx, (name, hist) in enumerate(self.hists.items()):
            CMS.cmsDraw(hist, "Hist", fcolor=ROOT.kWhite, lcolor=self.PALLETE[idx], lwidth=2, lstyle=ROOT.kDashed)
            CMS.cmsDraw(hist, "LE", lcolor=self.PALLETE[idx], lwidth=2, lstyle=ROOT.kDashed,
                                    fcolor=ROOT.kWhite, msize=0.)
            self.leg.AddEntry(hist, name, "LE")
        self.canv.cd(1).RedrawAxis()

    def drawRatioPad(self):
        self.canv.cd(2)
        CMS.GetcmsCanvasHist(self.canv.GetPad(2)).GetYaxis().SetTitleSize(0.08)
        CMS.GetcmsCanvasHist(self.canv.GetPad(2)).GetYaxis().SetTitleOffset(0.8)
        CMS.cmsDrawLine(self.ref_line, lcolor=ROOT.kBlack, lstyle=ROOT.kDotted)
        for idx, (name, hist) in enumerate(self.ratio_hists.items()):
            CMS.cmsDraw(hist, "Hist", fcolor=ROOT.kWhite, lcolor=self.PALLETE[idx], lwidth=2, lstyle=ROOT.kDashed)
            CMS.cmsDraw(hist, "PLE", lcolor=self.PALLETE[idx], lwidth=2, lstyle=ROOT.kDashed,
                                    fcolor=ROOT.kWhite, msize=0.)
        self.canv.cd(2).RedrawAxis()


class StackedCanvas():
    def __init__(self, data, hists, config):
        super().__init__()
        # store histogram and config
        self.data = data
        self.hists = hists
        self.stack = ROOT.THStack("stack", "stack")

        # Sumw2 should be called for error calculation
        self.data.Sumw2()
        for hist in self.hists.values():
            hist.Sumw2()

        if len(hists) > 6:
            self.PALLETE = PALLETE_LONG
        else:
            self.PALLETE = PALLETE

        # Set histogram binning
        if "rebin" in config.keys():
            self.data.Rebin(config["rebin"])
            for hist in self.hists.values():
                hist.Rebin(config["rebin"])
        elif len(config["xRange"]) > 2:
            # Create variable binning array from config
            bins = array('d', config["xRange"])
            # Rebin histograms with variable bin sizes
            self.data = self.data.Rebin(len(bins)-1, self.data.GetName()+"_rebin", bins)
            for name, hist in self.hists.items():
                self.hists[name] = hist.Rebin(len(bins)-1, hist.GetName()+"_rebin", bins)
        else:
            pass

        # make necessary duplicates
        self.systematics = None
        for hist in self.hists.values():
            if self.systematics is None: self.systematics = hist.Clone("syst")
            else: self.systematics.Add(hist)

        # Ratio pad, built by hand rather than with Divide().
        #
        # Divide() folds the prediction's error into every point, so the band
        # travels with the data and there is nothing to read the agreement
        # against. Split them instead, which is the usual CMS convention:
        #   ratio_band  a band AT 1 carrying the prediction's relative error
        #   ratio       the points, carrying the DATA error only
        self.ratio = self.data.Clone("ratio")
        self.ratio_band = self.systematics.Clone("ratio_band")
        for i in range(1, self.ratio.GetNbinsX() + 1):
            pred = self.systematics.GetBinContent(i)
            self.ratio_band.SetBinContent(i, 1.)
            if pred > 0.:
                self.ratio.SetBinContent(i, self.data.GetBinContent(i) / pred)
                self.ratio.SetBinError(i, self.data.GetBinError(i) / pred)
                self.ratio_band.SetBinError(i, self.systematics.GetBinError(i) / pred)
            else:
                self.ratio.SetBinContent(i, 0.)
                self.ratio.SetBinError(i, 0.)
                self.ratio_band.SetBinError(i, 0.)
        ymin = 0.
        ymax = self.systematics.GetMaximum()*2
        if "logy" in config.keys() and config['logy']:
            ymin = 1e-3
            ymax = self.systematics.GetMaximum()*1e3
        # Explicit override. Auto-scaling is per canvas, so two panels meant to
        # be read side by side (a flat|neural pair) otherwise get different y
        # axes and cannot be compared by eye.
        ymin = config.get("yMin", ymin)
        ymax = config.get("yMax", ymax)
  
        # Default settings. Every label below is config-driven with the old
        # hardcoded value as the default, so existing callers are unaffected.
        # The closure figures need 13 TeV / "Work in progress" / "Obs / Exp".
        CMS.SetEnergy(config.get("energy", 13.6))
        CMS.SetExtraText(config.get("extraText", "Preliminary"))
        # cmsstyle keeps this as a module global, so it is reset on every canvas:
        # one caller's "CMS Simulation" must not leak into the next figure.
        CMS.SetCmsText(config.get("cmsText", "CMS"))
        # 61 is precision 1, which TLatex prints verbatim; a cmsText with
        # #font/#scale markup needs 62 (same Helvetica Bold, precision 2).
        CMS.SetCmsTextFont(config.get("cmsTextFont", 61))
        if "lumi" in config:
            CMS.SetLumi(config["lumi"])
        # SetLumi always appends "fb^{-1}"; lumiText replaces the text in front of the energy, without a unit.
        if "lumiText" in config:
            CMS.cmsstyle.cms_lumi = config["lumiText"]
        self.canv = CMS.cmsDiCanvas("", config["xRange"][0], config["xRange"][-1], ymin, ymax, config["yRange"][0], config["yRange"][1], config["xTitle"], config["yTitle"], config.get("ratioTitle", "Data / Pred"), square=True, iPos=11, extraSpace=0)
        # ROOT ends the right-aligned lumiText short of the frame; lumiTextDX (pad NDC) moves it onto the line.
        for prim in self.canv.cd(1).GetListOfPrimitives():
            if "lumiText" in config and prim.InheritsFrom("TLatex") and prim.GetTitle().startswith(config["lumiText"]):
                prim.SetX(prim.GetX() + config.get("lumiTextDX", 0.))
        self.dataLabel = config.get("dataLabel", "Data")
        self.systLabel = config.get("systLabel", "Stat+Syst")
        # Legend box in pad NDC: (x1, y1, x2, y2), (0,0) = bottom-left of the
        # upper pad, (1,1) = top-right. The entries are spaced evenly over
        # y2 - y1, so that span sets the row spacing as well as the height.
        # Default is AN-25-154 Fig. 51: top-right corner, three rows over 0.30.
        x1, y1, x2, y2 = config.get("legend", (0.70, 0.58, 0.94, 0.88))
        self.leg = CMS.cmsLeg(x1, y1, x2, y2,
                              textSize=config.get("legendTextSize", 0.04),
                              columns=1)

    def drawPadUp(self):
        self.canv.cd(1)
        self.leg.AddEntry(self.data, self.dataLabel, "PE")
        CMS.cmsDrawStack(self.stack, self.leg, self.hists)
        CMS.cmsDraw(self.systematics, "E2", fcolor=ROOT.kBlack, fstyle=3004, msize=0.)
        CMS.cmsDraw(self.data, "PE", mcolor=ROOT.kBlack, msize=1.)
        self.leg.AddEntry(self.systematics, self.systLabel, "FE2")
        self.canv.cd(1).RedrawAxis()

    def drawPadDown(self):
        self.canv.cd(2)
        # Band first so the points sit on top of it. "PE" gives the marker with
        # both error bars, matching how the data is drawn in the upper pad.
        CMS.cmsDraw(self.ratio_band, "E2", fcolor=ROOT.kBlack, fstyle=3004,
                    lcolor=ROOT.kBlack, lwidth=0, msize=0.)
        CMS.cmsDraw(self.ratio, "PE", fcolor=ROOT.kWhite, lcolor=ROOT.kBlack,
                    mcolor=ROOT.kBlack, msize=1.)
        self.canv.cd(2).RedrawAxis()