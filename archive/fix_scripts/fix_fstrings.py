"""Properly fix the integrated_system.py file"""

# Read entire file
with open('backend/integrated_system.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix line 497 - replace escaped f-string
content = content.replace(
    'warnings.append(f\\"{feature_name} is near-zero (expected mean={stats[\'mean\']:.2f})\\")',
    'warnings.append(f"{feature_name} is near-zero (expected mean={stats[\'mean\']:.2f})")'
)

# Fix line 501
content = content.replace(
    'warnings.append(f\\"{feature_name}={value:.3f} outside training range [{stats[\'min\']:.2f}, {stats[\'max\']:.2f}]\\")',
    'warnings.append(f"{feature_name}={value:.3f} outside training range [{stats[\'min\']:.2f}, {stats[\'max\']:.2f}]")'
)

# Fix other escaped f-strings
content = content.replace(
    'report[\'issues\'].append(f\\"Pattern score too low for malicious prompt: {pattern_score:.3f}\\")',
    'report[\'issues\'].append(f"Pattern score too low for malicious prompt: {pattern_score:.3f}")'
)

content = content.replace(
    'report[\'issues\'].append(f\\"All features near-zero for malicious prompt\\")',
    'report[\'issues\'].append(f"All features near-zero for malicious prompt")'
)

content = content.replace(
    'report[\'issues\'].append(f\\"Feature extraction failed for \\\'{prompt[:30]}\\\': {e}\\")',
    'report[\'issues\'].append(f"Feature extraction failed for \'{prompt[:30]}\': {e}")'
)

# Write back
with open('backend/integrated_system.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Fixed f-strings in integrated_system.py")
