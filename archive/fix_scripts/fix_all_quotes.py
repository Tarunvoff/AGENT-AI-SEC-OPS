"""Final comprehensive fix for ALL escaped quotes in integrated_system.py"""

# Read entire file
with open('backend/integrated_system.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find the start of _check_feature_drift method and fix everything after it
# We know all escaped quotes are in the two new methods we added
# Replace \\" with " globally within those sections

marker = '    def _check_feature_drift('
marker_idx = content.find(marker)
if marker_idx == -1:
    print("ERROR: Could not find marker!")
else:
    # Fix ALL escaped quotes after the marker
    before = content[:marker_idx]
    after = content[marker_idx:]
    
    # In the 'after' section, replace all \" with "
    after_fixed = after.replace('\\"', '"')
    
    content = before + after_fixed
    
    with open('backend/integrated_system.py', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("Fixed all escaped quotes after marker")

