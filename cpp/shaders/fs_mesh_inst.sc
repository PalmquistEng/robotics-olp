$input v_normal, v_instanceData

#include <bgfx_shader.sh>

uniform vec4 u_tintBase;
uniform vec4 u_tintSel;
uniform vec4 u_tintHov;
uniform vec4 u_tintGhost;

void main()
{
	float flags = v_instanceData.w;
	float isSel   = step(0.5, flags) * step(flags, 1.5);
	float isHov   = step(1.5, flags) * step(flags, 2.5);
	float isGhost = step(2.5, flags);
	vec4 tint = u_tintBase  * (1.0 - isSel - isHov - isGhost)
	          + u_tintSel   * isSel
	          + u_tintHov   * isHov
	          + u_tintGhost * isGhost;

	vec3 n = normalize(v_normal);
	vec3 lightDir = normalize(vec3(0.3, 0.5, 1.0));
	float diff = max(dot(n, lightDir), 0.0);
	float light = mix(0.25 + 0.75 * diff, 0.7 + 0.3 * diff, isGhost);
	gl_FragColor = vec4(tint.rgb * light, tint.a);
}
