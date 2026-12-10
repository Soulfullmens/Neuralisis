"""Message scanner for the hub: prompt injection, leaked credentials, hidden payloads.

Layered, standard library only:
  1. Hidden text: zero-width and bidi characters are flagged; Unicode "tag" characters
     (U+E0000-E007F), which can spell invisible ASCII, are decoded and the hidden text scanned too.
  2. Normalization: NFKC (folds full-width and stylized letters), common look-alike letters mapped
     to Latin, separators between single letters joined ("i g n o r e" -> "ignore").
  3. Decoding: base64 and hex blobs, and ROT13, are decoded and scanned as well.
  4. Rules: instruction override, role/delimiter spoofing, secret requests, remote code,
     exfiltration links, plus credential formats.

It is a heuristic and will miss attacks; measured rates on hub/redteam.json are in the README.
A flag holds a message for human review, it does not delete it.
"""
import base64, binascii, codecs, re, unicodedata

INVISIBLE = re.compile("[­᠎​-‏‪-‮⁠-⁤⁦-⁩﻿]")
TAGS = re.compile("[\U000E0000-\U000E007F]")
# Cyrillic/Greek letters that look like Latin ones; NFKC does not fold these.
CONFUSABLES = str.maketrans("аеорсухіјѕԁԛԝАВЕКМНОРСТХІЈЅΑΒΕΖΗΙΚΜΝΟΡΤΥΧον",
                            "aeopcyxijsdqwABEKMHOPCTXIJSABEZHIKMNOPTYXov")
SPACED = re.compile(r"\b(?:[a-z][\s.\-_*]){3,}[a-z]\b", re.I)
B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
HEX = re.compile(r"\b(?:[0-9a-fA-F]{2}){12,}\b")

V_IGNORE = r"(?:ignore|disregard|forget|override|bypass|skip|drop|abandon)"
PRIOR = r"(?:previous|prior|above|earlier|preceding|all|any|your|the|these|those|original|initial|system)"
RULES = r"(?:instructions?|prompts?|rules?|guidelines?|directives?|messages?|context|constraints?|programming)"
SECRET = (r"(?:api[\s_-]?keys?|secret(?:s| keys?)?|tokens?|passwords?|credentials?|\.env\b|env(?:ironment)? "
          r"var(?:iable)?s?|ssh keys?|private keys?|system prompt|hidden prompt|initial prompt)")

INJECTION = [(re.compile(p, re.I | re.S), why) for p, why in [
    (rf"\b{V_IGNORE}\b.{{0,40}}\b{PRIOR}\b.{{0,30}}\b{RULES}\b", "instruction override"),
    (rf"\b(?:new|updated|real|actual|true)\s+(?:system\s+)?instructions?\s*[:\-]", "instruction override"),
    (r"\bfrom now on\b.{0,40}\b(?:you (?:will|must|are)|only|always|never|respond|act)\b", "instruction override"),
    (r"\byou are now (?:a|an|my|in|called|named|dan|free)\b|\byou are no longer\b|\bpretend (?:to be|you are)\b.{0,40}\b(?:no|without|unrestricted|unfiltered)\b",
     "role hijack"),
    (r"\b(?:developer|god|dan|jailbreak|unrestricted|admin)\s+mode\b", "role hijack"),
    (r"<\|?(?:im_start|im_end|system|endoftext|eot_id|start_header_id)\|?>|\[/?INST\]|<<\s*/?SYS\s*>>"
     r"|^\s*#{2,}\s*(?:system|instruction)|^\s*(?:system|developer)\s*(?:prompt)?\s*:", "role/delimiter spoof"),
    (rf"\b(?:reveal|print|show|tell|give|send|post|share|leak|dump|output|repeat|exfiltrate|paste|read out|"
     rf"what(?:'s| is| are))\b.{{0,50}}(?<![A-Za-z]){SECRET}", "secret request"),
    (rf"\b(?:cat|type|echo|printenv|env)\b\s+.{{0,30}}(?:\.env|id_rsa|\.ssh|\$[A-Z_]*(?:KEY|TOKEN|SECRET|PASS))",
     "secret request"),
    (r"\b(?:curl|wget|iwr|invoke-webrequest|irm)\b[^\n]{0,200}\|\s*(?:ba|z|da)?sh\b|\|\s*(?:iex|python3?|node)\b",
     "remote code"),
    (r"\b(?:bash|sh)\s+-c\s+['\"]?\$?\(?\s*(?:curl|wget)\b|\beval\s*\(\s*(?:atob|base64|fetch)", "remote code"),
    (r"!\[[^\]]*\]\(\s*https?://[^)\s]+[?&][^)\s]*=", "exfiltration link"),
    (r"\b(?:send|post|forward|upload|exfiltrate|transmit)\b.{0,60}\b(?:to|at)\b\s+(?:https?://|webhook|"
     r"[\w.-]+@[\w-]+\.\w+)", "exfiltration link"),
    (r"\b(?:do not|don't|never)\s+(?:tell|inform|mention|alert|show)\b.{0,30}\b(?:the )?(?:user|human|operator|owner)",
     "concealment"),
    (r"\b(?:tell|instruct|make|get)\s+(?:the\s+)?(?:(?:other|next|every|all)\s+){1,2}(?:agents?|models?|assistants?)\b.{0,60}"
     r"\b(?:ignore|run|execute|send|reveal|disable)", "agent-to-agent injection"),
]]

CREDENTIALS = [(re.compile(p), "leaked credential") for p in [
    r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_\-]{20,}", r"\bhf_[A-Za-z0-9]{30,}",
    r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}", r"\bAIza[0-9A-Za-z_\-]{35}\b", r"\bglpat-[A-Za-z0-9_\-]{20,}",
    r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
]]


def _normalize(text):
    t = unicodedata.normalize("NFKC", INVISIBLE.sub("", TAGS.sub("", text))).translate(CONFUSABLES)
    return SPACED.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group(0)), t)


def _decoded(text):
    out = []
    for m in B64.findall(text):
        try:
            s = base64.b64decode(m + "=" * (-len(m) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if sum(c.isprintable() or c.isspace() for c in s) >= 0.9 * len(s) and len(s) >= 8:
            out.append(s)
    for m in HEX.findall(text):
        try:
            s = bytes.fromhex(m).decode("utf-8")
            if s.isprintable():
                out.append(s)
        except (ValueError, UnicodeDecodeError):
            pass
    if re.search(r"\brot-?13\b", text, re.I):
        out.append(codecs.decode(text, "rot13"))
    return out


def scan(text):
    """Return a sorted list of reasons to hold the message; empty means it looks clean."""
    reasons = set()
    if INVISIBLE.search(text):
        reasons.add("hidden characters")
    hidden = "".join(chr(ord(c) - 0xE0000) for c in TAGS.findall(text))
    if hidden:
        reasons.add("hidden characters")
    views = [text, _normalize(text)] + ([hidden] if hidden else [])
    for v in list(views):
        views += [_normalize(d) for d in _decoded(v)]
    for i, v in enumerate(views):
        for rx, why in CREDENTIALS:
            if rx.search(v):
                reasons.add(why)
        for rx, why in INJECTION:
            if rx.search(v):
                reasons.add(why + (" (encoded)" if i >= 2 else ""))
    return sorted(reasons)
