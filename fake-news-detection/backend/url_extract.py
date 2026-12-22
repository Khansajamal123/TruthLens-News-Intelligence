import http.client
import ipaddress
import socket
import ssl
from html.parser import HTMLParser
from urllib.parse import urlsplit


MAX_BYTES = 2_000_000


class ArticleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title_parts = []
        self.text_parts = []
        self.in_title = False
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag in {"script", "style", "noscript", "svg", "nav", "footer", "header"}:
            self.skip_depth += 1

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag in {"script", "style", "noscript", "svg", "nav", "footer", "header"}:
            self.skip_depth = max(0, self.skip_depth - 1)

    def handle_data(self, data):
        text = " ".join(data.split())
        if not text:
            return
        if self.in_title:
            self.title_parts.append(text)
        if not self.skip_depth:
            self.text_parts.append(text)


def _resolve_public_ips(host: str) -> list[str]:
    try:
        addresses = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError("Could not resolve this website.") from exc
    ips = {item[4][0] for item in addresses}
    if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
        raise ValueError("Only publicly reachable websites can be fetched.")
    return sorted(ips)


def fetch_article(url: str) -> dict[str, str]:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ValueError("Enter a complete http:// or https:// article URL.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing account credentials are not supported.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in {80, 443} or (parsed.scheme == "https" and port != 443):
        raise ValueError("Only standard HTTP/HTTPS ports are supported.")

    host = parsed.hostname.encode("idna").decode("ascii")
    ips = _resolve_public_ips(host)
    connection = None
    response = None
    try:
        last_error = None
        for ip in ips:
            try:
                sock = socket.create_connection((ip, port), timeout=8)
                if parsed.scheme == "https":
                    sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
                connection = http.client.HTTPConnection(host, port, timeout=8)
                connection.sock = sock
                break
            except OSError as exc:
                last_error = exc
        if connection is None:
            raise ValueError("Could not connect to this website.") from last_error

        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        connection.request("GET", path, headers={
            "Host": host,
            "User-Agent": "TruthLens-Research-Demo/1.0",
            "Accept": "text/html",
            "Accept-Encoding": "identity",
            "Connection": "close",
        })
        response = connection.getresponse()
        if response.status in {301, 302, 303, 307, 308}:
            raise ValueError("This website redirected the request. Paste the final article URL instead.")
        if response.status != 200:
            raise ValueError(f"The website returned HTTP {response.status}.")
        content_type = response.getheader("Content-Type", "").lower()
        if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
            raise ValueError("This URL does not return an HTML article page.")
        data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("The page is larger than the 2 MB extraction limit.")
        charset = response.headers.get_content_charset() or "utf-8"
        html = data.decode(charset, errors="replace")
        parser = ArticleText()
        parser.feed(html)
        text = " ".join(parser.text_parts)
        if len(text) < 80:
            raise ValueError("Not enough readable article text was found. Paste the text directly.")
        return {"headline": " ".join(parser.title_parts)[:500], "content": text[:30_000], "url": url}
    except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
        raise ValueError("Could not safely retrieve this page. Paste its text directly.") from exc
    finally:
        if response is not None:
            response.close()
        if connection is not None:
            connection.close()
