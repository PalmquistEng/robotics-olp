$input v_normal, v_instanceData

#include <bgfx_shader.sh>

uniform vec4 u_tintBase;
uniform vec4 u_tintSel;
uniform vec4 u_tintHov;

void main()
{
	float flags = v_instanceData.w;
	float isSel = step(0.5, flags) * step(flags, 1.5);
	float isHov = step(1.5, flags);
	vec4 tint = u_tintBase * (1.0 - isSel - isHov)
	          + u_tintSel  * isSel
	          + u_tintHov  * isHov;

	vec3 n = normalize(v_normal);
	vec3 lightDir = normalize(vec3(0.3, 0.5, 1.0));
	float diff = max(dot(n, lightDir), 0.0);
	float light = 0.25 + 0.75 * diff;
	gl_FragColor = vec4(tint.rgb * light, tint.a);
}
