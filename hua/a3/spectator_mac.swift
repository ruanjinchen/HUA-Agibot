// A separate, read-only window. Leave keyboard focus with the operator's browser.
import AppKit
import WebKit

func fail(_ reason: String) -> Never {
    FileHandle.standardError.write(Data("HUA spectator: \(reason)\n".utf8))
    exit(1)
}

final class Viewer: NSObject, NSWindowDelegate, WKNavigationDelegate {
    func windowWillClose(_ notification: Notification) {
        NSApp.terminate(nil)
    }

    func webView(_ view: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                 withError error: Error) {
        fail("Cannot connect to the local page (\((error as NSError).code)).")
    }

    func webView(_ view: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        fail("Page failed to load (\((error as NSError).code)).")
    }

    func webViewWebContentProcessDidTerminate(_ view: WKWebView) {
        fail("WebKit stopped.")
    }

    func webView(_ view: WKWebView, didFinish navigation: WKNavigation!) {
        let ready = """
        !!document.getElementById('film') &&
          typeof stream === 'function' && typeof pollState === 'function'
        """
        view.evaluateJavaScript(ready) { result, error in
            if error != nil || result as? Bool != true {
                fail("Could not initialize the viewer script.")
            }
            self.checkFirstFrame(view)
        }
    }

    func checkFirstFrame(_ view: WKWebView) {
        let image = "document.getElementById('film').naturalWidth"
        view.evaluateJavaScript(image) { result, _ in
            if let width = result as? Int, width > 0 {
                let display = view.window?.screen?.localizedName ?? "unknown"
                NSLog("HUA spectator ready on %@ (%d px)", display, width)
            } else {
                DispatchQueue.main.asyncAfter(deadline: .now() + 1) {
                    self.checkFirstFrame(view)
                }
            }
        }
    }
}

let args = CommandLine.arguments
guard (2...3).contains(args.count), let url = URL(string: args[1]),
      url.scheme == "http", url.host == "127.0.0.1", url.port != nil else {
    fail("Expected a loopback URL and an optional display number.")
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let screens = NSScreen.screens
guard let number = Int(args.count == 3 ? args[2] : "2"), number > 0, number <= screens.count else {
    fail("Requested display unavailable (\(screens.count) connected).")
}

let viewer = Viewer()
let config = WKWebViewConfiguration()
config.websiteDataStore = .nonPersistent()
if #available(macOS 12.3, *) {
    config.preferences.isElementFullscreenEnabled = true
}
let web = WKWebView(frame: .zero, configuration: config)
web.navigationDelegate = viewer
let frame = screens[number - 1].visibleFrame
let window = NSWindow(contentRect: frame, styleMask: [.titled, .closable, .miniaturizable, .resizable],
                      backing: .buffered, defer: true)
window.delegate = viewer
window.title = "HUA · AgiBot A3 Follow Camera"
window.appearance = NSAppearance(named: .darkAqua)
window.toolbarStyle = .unifiedCompact
window.collectionBehavior = [.fullScreenPrimary]
window.contentView = web
window.setFrame(frame, display: false)
window.orderFrontRegardless()
web.load(URLRequest(url: url))
app.run()
